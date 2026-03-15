"""Second-pass event stabilization to suppress flicker and count suspected ID switches."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.events.event_rules import (
    is_contact_condition,
    is_suspected_id_switch_candidate,
)
from embodied_data_demo.events.event_types import CONTACT, ENTER, EXIT, ParsedEvent, SEPARATE
from embodied_data_demo.tracking.track_types import TrackedObject


LOGGER = get_logger("embodied_data_demo.event_stabilizer")


@dataclass
class EventStabilizationConfig:
    """Configuration for event stabilization and id-switch suppression."""

    enable: bool
    enter_min_persist_frames: int
    exit_min_missing_frames: int
    contact_min_frames: int
    separate_min_frames: int
    id_switch_merge_window_frames: int
    id_switch_center_distance_px: float
    id_switch_iou_threshold: float
    suppress_flicker_events: bool
    contact_iou_threshold: float
    contact_center_distance_threshold: float


@dataclass
class _PendingEvent:
    """Raw event waiting for stabilization confirmation."""

    event: ParsedEvent
    counter: int = 0


@dataclass
class _TrackSnapshot:
    """Last-seen lightweight track info for id-switch heuristics."""

    track_id: int
    class_name: str
    frame_id: int
    timestamp_ms: float
    bbox_xyxy: list[float]


class EventStabilizer:
    """Stabilize raw parser events before they are written to `events.jsonl`."""

    def __init__(self, config: EventStabilizationConfig) -> None:
        self.config = config
        self._pending_enters: dict[int, _PendingEvent] = {}
        self._pending_exits: dict[int, _PendingEvent] = {}
        self._pending_contacts: dict[tuple[int, int], _PendingEvent] = {}
        self._pending_separates: dict[tuple[int, int], _PendingEvent] = {}
        self._recent_exits: deque[_TrackSnapshot] = deque()
        self._last_seen_tracks: dict[int, _TrackSnapshot] = {}
        self._suppress_tracks_until: dict[int, int] = {}
        self._suppressed_event_count = 0
        self._suspected_id_switch_count = 0
        self._short_gap_relink_count = 0

    def update(
        self,
        raw_events: list[ParsedEvent],
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        """Return stabilized events for the current frame."""

        if not self.config.enable:
            return raw_events

        current_objects = {obj.track_id: obj for obj in tracked_objects if obj.track_id >= 0}
        stable_events: list[ParsedEvent] = []

        self._prune_recent_exits(frame_id)
        self._prune_suppression_windows(frame_id)

        for raw_event in raw_events:
            if raw_event.event_type == EXIT:
                self._handle_exit_candidate(raw_event, frame_id)

        for raw_event in raw_events:
            if raw_event.event_type == EXIT:
                continue
            if raw_event.event_type == ENTER:
                self._handle_enter_candidate(raw_event, current_objects, frame_id)
                continue
            if raw_event.event_type == CONTACT:
                self._handle_pair_candidate(raw_event, self._pending_contacts)
                continue
            if raw_event.event_type == SEPARATE:
                self._handle_pair_candidate(raw_event, self._pending_separates)
                continue

            stable_events.append(raw_event)

        stable_events.extend(self._confirm_pending(current_objects, frame_id, timestamp_ms))
        self._update_last_seen(current_objects, frame_id, timestamp_ms)
        return stable_events

    def summary(self) -> dict[str, int | bool]:
        """Return stabilization counters for QA and session metadata."""

        return {
            "enabled": self.config.enable,
            "suspected_id_switch_count": self._suspected_id_switch_count,
            "suppressed_event_count": self._suppressed_event_count,
            "short_gap_relink_count": self._short_gap_relink_count,
        }

    def reset(self) -> None:
        """Reset all pending state and counters for a new session."""

        self._pending_enters.clear()
        self._pending_exits.clear()
        self._pending_contacts.clear()
        self._pending_separates.clear()
        self._recent_exits.clear()
        self._last_seen_tracks.clear()
        self._suppress_tracks_until.clear()
        self._suppressed_event_count = 0
        self._suspected_id_switch_count = 0
        self._short_gap_relink_count = 0

    def _handle_enter_candidate(
        self,
        raw_event: ParsedEvent,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
    ) -> None:
        track_id = self._single_track_id(raw_event)
        current_object = current_objects.get(track_id)
        if current_object is None:
            self._suppress(raw_event, "enter candidate has no visible track")
            return

        matched_exit = self._matched_recent_exit(current_object, frame_id)
        if matched_exit is not None:
            self._suspected_id_switch_count += 1
            self._short_gap_relink_count += 1
            LOGGER.info(
                "suspected id switch detected: old=%s new=%s class=%s",
                matched_exit.track_id,
                track_id,
                current_object.class_name,
            )
            if self.config.suppress_flicker_events:
                if matched_exit.track_id in self._pending_exits:
                    pending_exit = self._pending_exits.pop(matched_exit.track_id)
                    self._suppress(pending_exit.event, "exit suppressed by suspected id switch")
                self._suppress(raw_event, "enter suppressed by suspected id switch")
                suppression_until = frame_id + max(
                    self.config.contact_min_frames,
                    self.config.separate_min_frames,
                )
                self._suppress_tracks_until[matched_exit.track_id] = suppression_until
                self._suppress_tracks_until[track_id] = suppression_until
                return

        self._pending_enters[track_id] = _PendingEvent(event=raw_event)

    def _handle_exit_candidate(self, raw_event: ParsedEvent, frame_id: int) -> None:
        track_id = self._single_track_id(raw_event)
        snapshot = self._last_seen_tracks.get(track_id)
        if snapshot is not None:
            self._recent_exits.append(snapshot)
        else:
            participant = raw_event.participants[0]
            self._recent_exits.append(
                _TrackSnapshot(
                    track_id=track_id,
                    class_name=participant.class_name,
                    frame_id=frame_id,
                    timestamp_ms=raw_event.end_time_ms,
                    bbox_xyxy=[],
                )
            )
        self._pending_exits[track_id] = _PendingEvent(event=raw_event)

    def _handle_pair_candidate(
        self,
        raw_event: ParsedEvent,
        store: dict[tuple[int, int], _PendingEvent],
    ) -> None:
        pair_key = self._pair_key(raw_event)
        store[pair_key] = _PendingEvent(event=raw_event)

    def _confirm_pending(
        self,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        del timestamp_ms

        stable_events: list[ParsedEvent] = []

        for track_id in list(self._pending_enters.keys()):
            pending = self._pending_enters[track_id]
            if track_id not in current_objects:
                self._suppress(pending.event, "enter candidate disappeared before confirmation")
                self._pending_enters.pop(track_id, None)
                continue
            pending.counter += 1
            if pending.counter >= self.config.enter_min_persist_frames:
                stable_events.append(
                    self._finalize_event(
                        pending.event,
                        stabilization_type="enter",
                        required_frames=self.config.enter_min_persist_frames,
                    )
                )
                self._pending_enters.pop(track_id, None)

        for track_id in list(self._pending_exits.keys()):
            pending = self._pending_exits[track_id]
            if track_id in current_objects:
                self._suppress(pending.event, "exit candidate reappeared before confirmation")
                self._pending_exits.pop(track_id, None)
                continue
            pending.counter += 1
            if pending.counter >= self.config.exit_min_missing_frames:
                stable_events.append(
                    self._finalize_event(
                        pending.event,
                        stabilization_type="exit",
                        required_frames=self.config.exit_min_missing_frames,
                    )
                )
                self._pending_exits.pop(track_id, None)

        stable_events.extend(
            self._confirm_pair_events(
                current_objects=current_objects,
                pending_store=self._pending_contacts,
                required_frames=self.config.contact_min_frames,
                expect_contact=True,
                stabilization_type="contact",
            )
        )
        stable_events.extend(
            self._confirm_pair_events(
                current_objects=current_objects,
                pending_store=self._pending_separates,
                required_frames=self.config.separate_min_frames,
                expect_contact=False,
                stabilization_type="separate",
            )
        )

        return stable_events

    def _confirm_pair_events(
        self,
        current_objects: dict[int, TrackedObject],
        pending_store: dict[tuple[int, int], _PendingEvent],
        required_frames: int,
        expect_contact: bool,
        stabilization_type: str,
    ) -> list[ParsedEvent]:
        confirmed: list[ParsedEvent] = []

        for pair_key in list(pending_store.keys()):
            pending = pending_store[pair_key]
            track_a, track_b = pair_key
            first_object = current_objects.get(track_a)
            second_object = current_objects.get(track_b)

            if first_object is None or second_object is None:
                reason = (
                    "contact candidate lost participants before confirmation"
                    if expect_contact
                    else "separate candidate lost participants before confirmation"
                )
                self._suppress(pending.event, reason)
                pending_store.pop(pair_key, None)
                continue

            if any(self._is_track_suppressed(track_id) for track_id in pair_key):
                continue

            contact_now = is_contact_condition(
                first_object.bbox_xyxy,
                second_object.bbox_xyxy,
                contact_iou_threshold=self.config.contact_iou_threshold,
                contact_center_distance_threshold=self.config.contact_center_distance_threshold,
            )

            if expect_contact and not contact_now:
                self._suppress(pending.event, "contact candidate broke before confirmation")
                pending_store.pop(pair_key, None)
                continue
            if not expect_contact and contact_now:
                self._suppress(pending.event, "separate candidate re-contacted before confirmation")
                pending_store.pop(pair_key, None)
                continue

            pending.counter += 1
            if pending.counter >= required_frames:
                confirmed.append(
                    self._finalize_event(
                        pending.event,
                        stabilization_type=stabilization_type,
                        required_frames=required_frames,
                    )
                )
                pending_store.pop(pair_key, None)

        return confirmed

    def _matched_recent_exit(
        self,
        current_object: TrackedObject,
        frame_id: int,
    ) -> _TrackSnapshot | None:
        for recent_exit in reversed(self._recent_exits):
            if frame_id - recent_exit.frame_id > self.config.id_switch_merge_window_frames:
                continue
            if is_suspected_id_switch_candidate(
                old_class_name=recent_exit.class_name,
                new_class_name=current_object.class_name,
                old_bbox_xyxy=recent_exit.bbox_xyxy,
                new_bbox_xyxy=current_object.bbox_xyxy,
                center_distance_px=self.config.id_switch_center_distance_px,
                iou_threshold=self.config.id_switch_iou_threshold,
            ):
                return recent_exit
        return None

    def _update_last_seen(
        self,
        current_objects: dict[int, TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> None:
        for track_id, tracked_object in current_objects.items():
            self._last_seen_tracks[track_id] = _TrackSnapshot(
                track_id=track_id,
                class_name=tracked_object.class_name,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                bbox_xyxy=[float(value) for value in tracked_object.bbox_xyxy],
            )

    def _prune_recent_exits(self, frame_id: int) -> None:
        while (
            self._recent_exits
            and frame_id - self._recent_exits[0].frame_id > self.config.id_switch_merge_window_frames
        ):
            self._recent_exits.popleft()

    def _prune_suppression_windows(self, frame_id: int) -> None:
        expired = [
            track_id
            for track_id, until_frame in self._suppress_tracks_until.items()
            if until_frame < frame_id
        ]
        for track_id in expired:
            self._suppress_tracks_until.pop(track_id, None)

    def _is_track_suppressed(self, track_id: int) -> bool:
        return track_id in self._suppress_tracks_until

    def _finalize_event(
        self,
        event: ParsedEvent,
        *,
        stabilization_type: str,
        required_frames: int,
    ) -> ParsedEvent:
        event.evidence = {
            **event.evidence,
            "stabilized": True,
            "stabilization_type": stabilization_type,
            "stabilization_frames": required_frames,
        }
        return event

    def _suppress(self, event: ParsedEvent, reason: str) -> None:
        self._suppressed_event_count += 1
        LOGGER.info("suppressed event %s (%s): %s", event.event_id, event.event_type, reason)

    @staticmethod
    def _single_track_id(event: ParsedEvent) -> int:
        return int(event.participants[0].track_id)

    @staticmethod
    def _pair_key(event: ParsedEvent) -> tuple[int, int]:
        track_ids = sorted(int(participant.track_id) for participant in event.participants[:2])
        return (track_ids[0], track_ids[1])
