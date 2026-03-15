"""Minimal action builder for the standalone guided pick-cup task."""

from __future__ import annotations

from typing import Any

from embodied_data_demo.actions.action_types import ActionUnit


class GuidedPickCupActionBuilder:
    """Build the smallest action chain required by the guided cup task."""

    def build(
        self,
        *,
        session_id: str,
        guided_events: list[dict[str, Any]],
        hand_contact_records: list[dict[str, Any]] | None = None,
    ) -> list[ActionUnit]:
        events_by_type = {str(event.get("event_type", "")): event for event in guided_events}
        move_start = events_by_type.get("cup_move_start")
        move_end = events_by_type.get("cup_move_end")
        relocated = events_by_type.get("cup_relocated")
        if move_start is None:
            return []

        target_object = dict(move_start.get("target_object", {}) or {})
        if not target_object:
            participants = list(move_start.get("participants", []) or [])
            if participants:
                target_object = {
                    "track_id": int(participants[0].get("track_id", -1)),
                    "class_name": str(participants[0].get("class_name", "cup")),
                }
            else:
                target_object = {"track_id": -1, "class_name": "cup"}

        move_end_event = move_end or relocated or move_start
        linked_event_ids = [
            str(event.get("event_id", ""))
            for event in (move_start, move_end, relocated)
            if event is not None and event.get("event_id")
        ]
        target_track_id = int(target_object.get("track_id", -1))
        pick_contact_summary = self._summarize_hand_contacts(
            hand_contact_records or [],
            object_track_id=target_track_id,
            start_frame=max(0, int(move_start.get("start_frame", 0)) - 2),
            end_frame=int(move_start.get("end_frame", move_start.get("start_frame", 0))) + 2,
        )
        move_contact_summary = self._summarize_hand_contacts(
            hand_contact_records or [],
            object_track_id=target_track_id,
            start_frame=int(move_start.get("start_frame", 0)),
            end_frame=int(move_end_event.get("end_frame", move_start.get("end_frame", 0))),
        )
        place_contact_summary = self._summarize_hand_contacts(
            hand_contact_records or [],
            object_track_id=target_track_id,
            start_frame=max(0, int(move_end_event.get("start_frame", 0)) - 2),
            end_frame=int(move_end_event.get("end_frame", move_start.get("end_frame", 0))) + 2,
        )

        actions: list[ActionUnit] = []
        pick_up_end_frame = int(move_start.get("end_frame", move_start.get("start_frame", 0)))
        pick_up_end_time_ms = float(move_start.get("end_time_ms", move_start.get("start_time_ms", 0.0)))
        actions.append(
            ActionUnit(
                action_id="guided_action_00001",
                session_id=session_id,
                start_frame=int(move_start.get("start_frame", 0)),
                end_frame=pick_up_end_frame,
                start_time_ms=float(move_start.get("start_time_ms", 0.0)),
                end_time_ms=pick_up_end_time_ms,
                action_type="pick_up",
                agent={"track_id": -1, "class_name": "person"},
                object=target_object,
                evidence={
                    "linked_event_ids": [str(move_start.get("event_id", ""))],
                    "state_summary": {
                        "pre_motion_state": "static",
                        "post_motion_state": "moving",
                    },
                    "hand_contact_summary": pick_contact_summary,
                },
                confidence=self._adjust_confidence(0.76, pick_contact_summary),
                metadata={"action_scope": "guided_task"},
            )
        )

        actions.append(
            ActionUnit(
                action_id="guided_action_00002",
                session_id=session_id,
                start_frame=int(move_start.get("start_frame", 0)),
                end_frame=int(move_end_event.get("end_frame", move_start.get("end_frame", 0))),
                start_time_ms=float(move_start.get("start_time_ms", 0.0)),
                end_time_ms=float(move_end_event.get("end_time_ms", move_start.get("end_time_ms", 0.0))),
                action_type="move",
                agent={"track_id": -1, "class_name": "person"},
                object=target_object,
                evidence={
                    "linked_event_ids": linked_event_ids,
                    "state_summary": {
                        "motion_state": "moving",
                        "relocated": relocated is not None,
                    },
                    "hand_contact_summary": move_contact_summary,
                },
                confidence=self._adjust_confidence(0.84, move_contact_summary),
                metadata={"action_scope": "guided_task"},
            )
        )

        if move_end is not None or relocated is not None:
            actions.append(
                ActionUnit(
                    action_id="guided_action_00003",
                    session_id=session_id,
                    start_frame=int(move_end_event.get("start_frame", move_start.get("start_frame", 0))),
                    end_frame=int(move_end_event.get("end_frame", move_start.get("end_frame", 0))),
                    start_time_ms=float(move_end_event.get("start_time_ms", move_start.get("start_time_ms", 0.0))),
                    end_time_ms=float(move_end_event.get("end_time_ms", move_start.get("end_time_ms", 0.0))),
                    action_type="place",
                    agent={"track_id": -1, "class_name": "person"},
                    object=target_object,
                    evidence={
                        "linked_event_ids": [
                            str(event.get("event_id", ""))
                            for event in (move_end, relocated)
                            if event is not None and event.get("event_id")
                        ],
                        "state_summary": {
                            "pre_motion_state": "moving",
                            "post_motion_state": "static",
                        },
                        "hand_contact_summary": place_contact_summary,
                    },
                    confidence=self._adjust_confidence(
                        0.8 if relocated is not None else 0.68,
                        place_contact_summary,
                    ),
                    metadata={"action_scope": "guided_task"},
                )
            )

        return actions

    @staticmethod
    def _adjust_confidence(base_confidence: float, contact_summary: dict[str, Any]) -> float:
        peak_state = str(contact_summary.get("peak_contact_state", "far"))
        if peak_state == "sustained_contact":
            return min(base_confidence + 0.14, 0.98)
        if peak_state == "probable_contact":
            return min(base_confidence + 0.08, 0.98)
        if peak_state == "near":
            return min(base_confidence + 0.03, 0.98)
        return base_confidence

    @staticmethod
    def _summarize_hand_contacts(
        hand_contact_records: list[dict[str, Any]],
        *,
        object_track_id: int,
        start_frame: int,
        end_frame: int,
    ) -> dict[str, Any]:
        if object_track_id < 0:
            return {
                "peak_contact_state": "far",
                "peak_contact_duration": 0,
                "hand_ids": [],
                "num_contact_frames": 0,
            }

        state_rank = {
            "far": 0,
            "near": 1,
            "probable_contact": 2,
            "sustained_contact": 3,
        }
        hand_ids: set[str] = set()
        peak_state = "far"
        peak_duration = 0
        num_contact_frames = 0

        for record in hand_contact_records:
            frame_id = int(record.get("frame_id", -1))
            if frame_id < start_frame or frame_id > end_frame:
                continue
            matching_contacts = [
                contact
                for contact in list(record.get("contacts", []) or [])
                if int(contact.get("object_track_id", -1)) == object_track_id
            ]
            if not matching_contacts:
                continue
            num_contact_frames += 1
            for contact in matching_contacts:
                hand_ids.add(str(contact.get("hand_id", "unknown")))
                peak_duration = max(peak_duration, int(contact.get("contact_duration", 0)))
                contact_state = str(contact.get("contact_state", "far"))
                if state_rank.get(contact_state, 0) > state_rank.get(peak_state, 0):
                    peak_state = contact_state

        return {
            "peak_contact_state": peak_state,
            "peak_contact_duration": peak_duration,
            "hand_ids": sorted(hand_ids),
            "num_contact_frames": num_contact_frames,
            "window_frame_range": [start_frame, end_frame],
        }
