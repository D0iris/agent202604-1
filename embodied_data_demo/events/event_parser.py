"""Rule-based event parser that emits deduplicated structured events."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from embodied_data_demo.events.event_buffer import EventBuffer
from embodied_data_demo.events.event_rules import (
    detect_approach_event,
    detect_contact_event,
    detect_enter_event,
    detect_exit_event,
    detect_move_event,
    detect_pick_event,
    detect_place_event,
    detect_separate_event,
    detect_stop_event,
)
from embodied_data_demo.events.event_types import (
    APPROACH,
    CONTACT,
    ENTER,
    EXIT,
    MOVE,
    PICK,
    PLACE,
    SEPARATE,
    STOP,
    EventParticipant,
    ParsedEvent,
)
from embodied_data_demo.tracking.track_types import TrackedObject


ACTOR_CLASSES = {"person", "hand"}


@dataclass
class EventParserConfig:
    """Runtime configuration for the rule-based event parser."""

    enable_event_parser: bool
    event_history_size: int
    min_event_duration_frames: int
    approach_distance_threshold: float
    contact_iou_threshold: float
    contact_center_distance_threshold: float
    enable_pick_place_rules: bool
    exit_absence_frames: int | None = None


@dataclass
class _TrackRuntime:
    """Per-track runtime state for debounced event generation."""

    class_name: str
    first_seen_frame: int
    first_seen_time_ms: float
    last_seen_frame: int
    last_seen_time_ms: float
    consecutive_seen: int = 0
    consecutive_missing: int = 0
    enter_emitted: bool = False
    stable_motion_mode: str | None = None
    moving_streak: int = 0
    static_streak: int = 0


@dataclass
class _PairRuntime:
    """Per-pair runtime state for approach/contact/separate/pick/place."""

    approach_active: bool = False
    contact_active: bool = False
    contact_streak: int = 0
    noncontact_streak: int = 0
    carrying: bool = False


class EventParser:
    """Parse structured events from tracked objects plus bounded history."""

    def __init__(self, config: EventParserConfig, event_buffer: EventBuffer) -> None:
        self.config = config
        self.event_buffer = event_buffer
        self._track_runtime: dict[int, _TrackRuntime] = {}
        self._pair_runtime: dict[tuple[int, int], _PairRuntime] = {}
        self._event_counter = 0
        self._event_count = 0

    def parse(
        self,
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        """Return newly triggered events for the current frame."""

        if not self.config.enable_event_parser:
            return []

        confirmed_objects = [tracked_object for tracked_object in tracked_objects if tracked_object.track_id >= 0]
        events: list[ParsedEvent] = []
        current_objects = {tracked_object.track_id: tracked_object for tracked_object in confirmed_objects}
        self.event_buffer.update(confirmed_objects, frame_id, timestamp_ms)

        events.extend(self._handle_track_presence(current_objects, frame_id, timestamp_ms))
        events.extend(self._handle_motion_events(current_objects, frame_id, timestamp_ms))
        events.extend(self._handle_pair_events(current_objects, frame_id, timestamp_ms))
        self._event_count += len(events)
        return events

    def reset(self) -> None:
        """Reset all parser state and bounded history."""

        self._track_runtime.clear()
        self._pair_runtime.clear()
        self._event_counter = 0
        self._event_count = 0
        self.event_buffer.reset()

    def event_count(self) -> int:
        """Return the number of emitted events so far in the current session."""

        return self._event_count

    def _handle_track_presence(
        self,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        events: list[ParsedEvent] = []

        for track_id, tracked_object in current_objects.items():
            runtime = self._track_runtime.get(track_id)
            if runtime is None:
                runtime = _TrackRuntime(
                    class_name=tracked_object.class_name,
                    first_seen_frame=frame_id,
                    first_seen_time_ms=timestamp_ms,
                    last_seen_frame=frame_id,
                    last_seen_time_ms=timestamp_ms,
                    consecutive_seen=1,
                )
                self._track_runtime[track_id] = runtime
            else:
                runtime.class_name = tracked_object.class_name
                runtime.last_seen_frame = frame_id
                runtime.last_seen_time_ms = timestamp_ms
                runtime.consecutive_seen = 1 if runtime.consecutive_missing > 0 else runtime.consecutive_seen + 1
                runtime.consecutive_missing = 0

            if detect_enter_event(
                consecutive_seen=runtime.consecutive_seen,
                min_frames=self.config.min_event_duration_frames,
                already_emitted=runtime.enter_emitted,
            ):
                events.append(
                    self._build_event(
                        event_type=ENTER,
                        start_frame=runtime.first_seen_frame,
                        end_frame=frame_id,
                        start_time_ms=runtime.first_seen_time_ms,
                        end_time_ms=timestamp_ms,
                        participants=[EventParticipant("subject", track_id, tracked_object.class_name)],
                        evidence={
                            "confidence": 0.95,
                            "rule_source": "detect_enter_event",
                            "keyframes": [runtime.first_seen_frame, frame_id],
                        },
                    )
                )
                runtime.enter_emitted = True

        for track_id in list(self._track_runtime.keys()):
            if track_id in current_objects:
                continue

            runtime = self._track_runtime[track_id]
            runtime.consecutive_missing += 1
            if detect_exit_event(
                consecutive_missing=runtime.consecutive_missing,
                min_frames=self.config.exit_absence_frames or self.config.min_event_duration_frames,
                has_entered=runtime.enter_emitted,
            ):
                exit_event = self._build_event(
                    event_type=EXIT,
                    start_frame=runtime.last_seen_frame,
                    end_frame=frame_id,
                    start_time_ms=runtime.last_seen_time_ms,
                    end_time_ms=timestamp_ms,
                    participants=[EventParticipant("subject", track_id, runtime.class_name)],
                    evidence={
                        "confidence": 0.9,
                        "rule_source": "detect_exit_event",
                        "keyframes": [runtime.last_seen_frame, frame_id],
                    },
                )
                events.append(exit_event)
                self._cleanup_track(track_id)

        return events

    def _handle_motion_events(
        self,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        del frame_id  # Current frame id is encoded in the tracked objects and event payloads.

        events: list[ParsedEvent] = []
        for track_id, tracked_object in current_objects.items():
            runtime = self._track_runtime[track_id]
            motion_state = str(tracked_object.object_state.get("motion_state", "unknown"))
            if motion_state == "moving":
                runtime.moving_streak += 1
                runtime.static_streak = 0
            elif motion_state == "static":
                runtime.static_streak += 1
                runtime.moving_streak = 0
            else:
                runtime.moving_streak = 0
                runtime.static_streak = 0

            if runtime.stable_motion_mode is None:
                if runtime.moving_streak >= self.config.min_event_duration_frames:
                    runtime.stable_motion_mode = "moving"
                elif runtime.static_streak >= self.config.min_event_duration_frames:
                    runtime.stable_motion_mode = "static"
                continue

            if detect_move_event(runtime.stable_motion_mode, runtime.moving_streak, self.config.min_event_duration_frames):
                runtime.stable_motion_mode = "moving"
                events.append(
                    self._build_event(
                        event_type=MOVE,
                        start_frame=max(
                            tracked_object.frame_id - self.config.min_event_duration_frames + 1,
                            runtime.first_seen_frame,
                        ),
                        end_frame=tracked_object.frame_id,
                        start_time_ms=max(
                            tracked_object.timestamp_ms
                            - (self.config.min_event_duration_frames - 1) * 33.0,
                            runtime.first_seen_time_ms,
                        ),
                        end_time_ms=timestamp_ms,
                        participants=[EventParticipant("subject", track_id, tracked_object.class_name)],
                        evidence={
                            "confidence": 0.88,
                            "rule_source": "detect_move_event",
                            "keyframes": [
                                max(
                                    tracked_object.frame_id - self.config.min_event_duration_frames + 1,
                                    runtime.first_seen_frame,
                                ),
                                tracked_object.frame_id,
                            ],
                        },
                    )
                )

            if detect_stop_event(runtime.stable_motion_mode, runtime.static_streak, self.config.min_event_duration_frames):
                runtime.stable_motion_mode = "static"
                events.append(
                    self._build_event(
                        event_type=STOP,
                        start_frame=max(
                            tracked_object.frame_id - self.config.min_event_duration_frames + 1,
                            runtime.first_seen_frame,
                        ),
                        end_frame=tracked_object.frame_id,
                        start_time_ms=max(
                            tracked_object.timestamp_ms
                            - (self.config.min_event_duration_frames - 1) * 33.0,
                            runtime.first_seen_time_ms,
                        ),
                        end_time_ms=timestamp_ms,
                        participants=[EventParticipant("subject", track_id, tracked_object.class_name)],
                        evidence={
                            "confidence": 0.88,
                            "rule_source": "detect_stop_event",
                            "keyframes": [
                                max(
                                    tracked_object.frame_id - self.config.min_event_duration_frames + 1,
                                    runtime.first_seen_frame,
                                ),
                                tracked_object.frame_id,
                            ],
                        },
                    )
                )

        return events

    def _handle_pair_events(
        self,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        events: list[ParsedEvent] = []
        active_pair_keys = {self._pair_key(first_id, second_id) for first_id, second_id in combinations(current_objects.keys(), 2)}

        for first_id, second_id in combinations(sorted(current_objects.keys()), 2):
            pair_key = self._pair_key(first_id, second_id)
            pair_runtime = self._pair_runtime.setdefault(pair_key, _PairRuntime())
            first_object = current_objects[first_id]
            second_object = current_objects[second_id]
            current_distance = self._center_distance(first_object, second_object)
            current_iou = self._bbox_iou(first_object.bbox_xyxy, second_object.bbox_xyxy)
            contact_condition = (
                current_iou >= self.config.contact_iou_threshold
                or current_distance <= self.config.contact_center_distance_threshold
            )

            if contact_condition:
                pair_runtime.contact_streak += 1
                pair_runtime.noncontact_streak = 0
            else:
                pair_runtime.noncontact_streak += 1
                pair_runtime.contact_streak = 0

            distances = self.event_buffer.get_pair_distances(
                first_id,
                second_id,
                self.config.min_event_duration_frames,
            )
            if detect_approach_event(
                distances=distances,
                distance_threshold=self.config.approach_distance_threshold,
                min_frames=self.config.min_event_duration_frames,
                already_active=pair_runtime.approach_active or pair_runtime.contact_active,
            ):
                pair_runtime.approach_active = True
                events.append(
                    self._build_event(
                        event_type=APPROACH,
                        start_frame=distances[-self.config.min_event_duration_frames][0],
                        end_frame=frame_id,
                        start_time_ms=max(
                            timestamp_ms - (self.config.min_event_duration_frames - 1) * 33.0,
                            0.0,
                        ),
                        end_time_ms=timestamp_ms,
                        participants=self._pair_participants(first_object, second_object),
                        evidence={
                            "confidence": 0.82,
                            "rule_source": "detect_approach_event",
                            "keyframes": [distances[-self.config.min_event_duration_frames][0], frame_id],
                            "distance_px": round(current_distance, 3),
                        },
                    )
                )
            elif current_distance > self.config.approach_distance_threshold * 1.2:
                pair_runtime.approach_active = False

            if detect_contact_event(
                current_iou=current_iou,
                current_distance=current_distance,
                contact_streak=pair_runtime.contact_streak,
                iou_threshold=self.config.contact_iou_threshold,
                center_distance_threshold=self.config.contact_center_distance_threshold,
                min_frames=self.config.min_event_duration_frames,
                already_active=pair_runtime.contact_active,
            ):
                pair_runtime.contact_active = True
                events.append(
                    self._build_event(
                        event_type=CONTACT,
                        start_frame=max(frame_id - self.config.min_event_duration_frames + 1, 0),
                        end_frame=frame_id,
                        start_time_ms=max(
                            timestamp_ms - (self.config.min_event_duration_frames - 1) * 33.0,
                            0.0,
                        ),
                        end_time_ms=timestamp_ms,
                        participants=self._pair_participants(first_object, second_object),
                        evidence={
                            "confidence": 0.9,
                            "rule_source": "detect_contact_event",
                            "keyframes": [max(frame_id - self.config.min_event_duration_frames + 1, 0), frame_id],
                            "bbox_iou": round(current_iou, 6),
                            "distance_px": round(current_distance, 3),
                        },
                    )
                )

            if detect_separate_event(
                noncontact_streak=pair_runtime.noncontact_streak,
                min_frames=self.config.min_event_duration_frames,
                contact_active=pair_runtime.contact_active,
            ):
                pair_runtime.contact_active = False
                pair_runtime.approach_active = False
                events.append(
                    self._build_event(
                        event_type=SEPARATE,
                        start_frame=max(frame_id - self.config.min_event_duration_frames + 1, 0),
                        end_frame=frame_id,
                        start_time_ms=max(
                            timestamp_ms - (self.config.min_event_duration_frames - 1) * 33.0,
                            0.0,
                        ),
                        end_time_ms=timestamp_ms,
                        participants=self._pair_participants(first_object, second_object),
                        evidence={
                            "confidence": 0.88,
                            "rule_source": "detect_separate_event",
                            "keyframes": [max(frame_id - self.config.min_event_duration_frames + 1, 0), frame_id],
                            "distance_px": round(current_distance, 3),
                        },
                    )
                )

            if self.config.enable_pick_place_rules:
                events.extend(
                    self._handle_pick_place(
                        pair_runtime=pair_runtime,
                        first_object=first_object,
                        second_object=second_object,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        center_distance=current_distance,
                    )
                )

        for pair_key in list(self._pair_runtime.keys()):
            if pair_key in active_pair_keys:
                continue
            pair_runtime = self._pair_runtime[pair_key]
            pair_runtime.contact_streak = 0
            pair_runtime.noncontact_streak = 0
            pair_runtime.approach_active = False
            if not pair_runtime.carrying:
                self._pair_runtime.pop(pair_key, None)

        return events

    def _handle_pick_place(
        self,
        pair_runtime: _PairRuntime,
        first_object: TrackedObject,
        second_object: TrackedObject,
        frame_id: int,
        timestamp_ms: float,
        center_distance: float,
    ) -> list[ParsedEvent]:
        actor_object_pair = self._actor_object_pair(first_object, second_object)
        if actor_object_pair is None:
            return []

        actor, target_object = actor_object_pair
        target_runtime = self._track_runtime.get(target_object.track_id)
        if target_runtime is None:
            return []

        events: list[ParsedEvent] = []
        if detect_pick_event(
            contact_active=pair_runtime.contact_active,
            carrying=pair_runtime.carrying,
            object_motion_mode=target_runtime.stable_motion_mode,
            moving_streak=target_runtime.moving_streak,
            center_distance=center_distance,
            distance_threshold=self.config.contact_center_distance_threshold,
            min_frames=self.config.min_event_duration_frames,
        ):
            pair_runtime.carrying = True
            events.append(
                self._build_event(
                    event_type=PICK,
                    start_frame=max(frame_id - self.config.min_event_duration_frames + 1, 0),
                    end_frame=frame_id,
                    start_time_ms=max(
                        timestamp_ms - (self.config.min_event_duration_frames - 1) * 33.0,
                        0.0,
                    ),
                    end_time_ms=timestamp_ms,
                    participants=[
                        EventParticipant("actor", actor.track_id, actor.class_name),
                        EventParticipant("object", target_object.track_id, target_object.class_name),
                    ],
                    evidence={
                        "confidence": 0.78,
                        "rule_source": "detect_pick_event",
                        "keyframes": [max(frame_id - self.config.min_event_duration_frames + 1, 0), frame_id],
                        "distance_px": round(center_distance, 3),
                    },
                    result={"carrying": True},
                )
            )

        if detect_place_event(
            carrying=pair_runtime.carrying,
            object_motion_mode=target_runtime.stable_motion_mode,
            static_streak=target_runtime.static_streak,
            noncontact_streak=pair_runtime.noncontact_streak,
            min_frames=self.config.min_event_duration_frames,
        ):
            pair_runtime.carrying = False
            events.append(
                self._build_event(
                    event_type=PLACE,
                    start_frame=max(frame_id - self.config.min_event_duration_frames + 1, 0),
                    end_frame=frame_id,
                    start_time_ms=max(
                        timestamp_ms - (self.config.min_event_duration_frames - 1) * 33.0,
                        0.0,
                    ),
                    end_time_ms=timestamp_ms,
                    participants=[
                        EventParticipant("actor", actor.track_id, actor.class_name),
                        EventParticipant("object", target_object.track_id, target_object.class_name),
                    ],
                    evidence={
                        "confidence": 0.76,
                        "rule_source": "detect_place_event",
                        "keyframes": [max(frame_id - self.config.min_event_duration_frames + 1, 0), frame_id],
                        "distance_px": round(center_distance, 3),
                    },
                    result={"carrying": False},
                )
            )

        return events

    def _cleanup_track(self, track_id: int) -> None:
        self._track_runtime.pop(track_id, None)
        for pair_key in [key for key in self._pair_runtime.keys() if track_id in key]:
            self._pair_runtime.pop(pair_key, None)

    def _build_event(
        self,
        *,
        event_type: str,
        start_frame: int,
        end_frame: int,
        start_time_ms: float,
        end_time_ms: float,
        participants: list[EventParticipant],
        evidence: dict,
        result: dict | None = None,
    ) -> ParsedEvent:
        self._event_counter += 1
        return ParsedEvent(
            event_id=f"event_{self._event_counter:08d}",
            event_type=event_type,
            start_frame=start_frame,
            end_frame=end_frame,
            start_time_ms=round(start_time_ms, 3),
            end_time_ms=round(end_time_ms, 3),
            duration_ms=round(max(0.0, end_time_ms - start_time_ms), 3),
            participants=participants,
            evidence=evidence,
            result=result or {},
        )

    @staticmethod
    def _pair_key(first_track_id: int, second_track_id: int) -> tuple[int, int]:
        return (min(first_track_id, second_track_id), max(first_track_id, second_track_id))

    @staticmethod
    def _center_distance(first_object: TrackedObject, second_object: TrackedObject) -> float:
        first_center = EventParser._center_xy(first_object.bbox_xyxy)
        second_center = EventParser._center_xy(second_object.bbox_xyxy)
        return ((first_center[0] - second_center[0]) ** 2 + (first_center[1] - second_center[1]) ** 2) ** 0.5

    @staticmethod
    def _bbox_iou(first_bbox: list[float], second_bbox: list[float]) -> float:
        ax1, ay1, ax2, ay2 = [float(value) for value in first_bbox]
        bx1, by1, bx2, by2 = [float(value) for value in second_bbox]
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        denominator = area_a + area_b - inter_area
        if denominator <= 0.0:
            return 0.0
        return inter_area / denominator

    @staticmethod
    def _center_xy(bbox_xyxy: list[float]) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)

    @staticmethod
    def _pair_participants(
        first_object: TrackedObject,
        second_object: TrackedObject,
    ) -> list[EventParticipant]:
        actor_object_pair = EventParser._actor_object_pair(first_object, second_object)
        if actor_object_pair is not None:
            actor, target_object = actor_object_pair
            return [
                EventParticipant("actor", actor.track_id, actor.class_name),
                EventParticipant("object", target_object.track_id, target_object.class_name),
            ]

        return [
            EventParticipant("object_a", first_object.track_id, first_object.class_name),
            EventParticipant("object_b", second_object.track_id, second_object.class_name),
        ]

    @staticmethod
    def _actor_object_pair(
        first_object: TrackedObject,
        second_object: TrackedObject,
    ) -> tuple[TrackedObject, TrackedObject] | None:
        first_label = first_object.class_name.lower()
        second_label = second_object.class_name.lower()
        if first_label in ACTOR_CLASSES and second_label not in ACTOR_CLASSES:
            return (first_object, second_object)
        if second_label in ACTOR_CLASSES and first_label not in ACTOR_CLASSES:
            return (second_object, first_object)
        return None
