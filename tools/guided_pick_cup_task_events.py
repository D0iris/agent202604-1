"""Minimal task-level event builder for guided_pick_cup_voice_test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from embodied_data_demo.actions.action_types import ActionUnit


@dataclass(frozen=True)
class CupObservation:
    """One per-frame cup observation used for task-event generation."""

    frame_id: int
    timestamp_ms: float
    track_id: int
    class_name: str
    center_xy: tuple[float, float]
    bbox_xyxy: list[float]
    motion_state: str
    confidence: float


@dataclass(frozen=True)
class GuidedTaskEvent:
    """Minimal guided task event normalized for JSONL writing."""

    event_id: str
    session_id: str
    event_type: str
    start_frame: int
    end_frame: int
    start_time_ms: float
    end_time_ms: float
    target_object: dict[str, Any]
    participants: list[dict[str, Any]]
    evidence: dict[str, Any]
    result: dict[str, Any]

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_time_ms - self.start_time_ms)

    def to_record(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time_ms": round(self.start_time_ms, 3),
            "end_time_ms": round(self.end_time_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "participants": self.participants,
            "target_object": dict(self.target_object),
            "evidence": dict(self.evidence),
            "result": dict(self.result),
            "event_scope": "guided_task",
        }


class GuidedPickCupTaskEventBuilder:
    """Generate the smallest useful motion events for one guided cup task."""

    def __init__(
        self,
        *,
        move_start_min_frames: int = 3,
        move_start_displacement_px: float = 18.0,
        move_end_min_static_frames: int = 3,
        relocated_displacement_px: float = 60.0,
        relocated_min_frames: int = 6,
        stabilization_window_frames: int = 5,
    ) -> None:
        self.move_start_min_frames = move_start_min_frames
        self.move_start_displacement_px = move_start_displacement_px
        self.move_end_min_static_frames = move_end_min_static_frames
        self.relocated_displacement_px = relocated_displacement_px
        self.relocated_min_frames = relocated_min_frames
        self.stabilization_window_frames = max(1, stabilization_window_frames)

    def build_from_frames(
        self,
        *,
        session_id: str,
        frames: list[dict[str, Any]],
    ) -> tuple[list[GuidedTaskEvent], dict[str, Any]]:
        observations = self._extract_best_cup_track(frames)
        observations = self._smoothed_observations(observations)
        summary = {
            "selected_cup_track_id": observations[0].track_id if observations else -1,
            "num_cup_frames": len(observations),
        }
        if not observations:
            return [], summary

        move_start_index = self._find_move_start_index(observations)
        if move_start_index is None:
            return [], summary

        move_end_index = self._find_move_end_index(observations, move_start_index)
        if move_end_index is None:
            move_end_index = len(observations) - 1

        start_obs = observations[0]
        move_start_obs = observations[move_start_index]
        move_end_obs = observations[move_end_index]
        displacement_px = _distance(start_obs.center_xy, move_end_obs.center_xy)
        move_frames = move_end_index - move_start_index + 1

        events: list[GuidedTaskEvent] = []
        target_object = {
            "track_id": move_start_obs.track_id,
            "class_name": move_start_obs.class_name,
        }

        events.append(
            GuidedTaskEvent(
                event_id="guided_event_00001",
                session_id=session_id,
                event_type="cup_move_start",
                start_frame=move_start_obs.frame_id,
                end_frame=min(move_end_obs.frame_id, observations[min(move_start_index + 1, len(observations) - 1)].frame_id),
                start_time_ms=move_start_obs.timestamp_ms,
                end_time_ms=observations[min(move_start_index + 1, len(observations) - 1)].timestamp_ms,
                target_object=target_object,
                participants=[{"role": "target_object", **target_object}],
                evidence={
                    "motion_evidence": {
                        "pre_state": observations[max(0, move_start_index - 1)].motion_state,
                        "current_state": move_start_obs.motion_state,
                        "min_moving_frames": self.move_start_min_frames,
                    },
                    "displacement_evidence": {
                        "baseline_frame": start_obs.frame_id,
                        "current_frame": move_start_obs.frame_id,
                        "displacement_px": round(_distance(start_obs.center_xy, move_start_obs.center_xy), 3),
                        "threshold_px": self.move_start_displacement_px,
                    },
                    "tracked_object_id": move_start_obs.track_id,
                },
                result={"movement_phase_started": True},
            )
        )

        if move_end_index > move_start_index:
            events.append(
                GuidedTaskEvent(
                    event_id="guided_event_00002",
                    session_id=session_id,
                    event_type="cup_move_end",
                    start_frame=max(move_start_obs.frame_id, observations[max(move_start_index, move_end_index - 1)].frame_id),
                    end_frame=move_end_obs.frame_id,
                    start_time_ms=observations[max(move_start_index, move_end_index - 1)].timestamp_ms,
                    end_time_ms=move_end_obs.timestamp_ms,
                    target_object=target_object,
                    participants=[{"role": "target_object", **target_object}],
                    evidence={
                        "motion_evidence": {
                            "pre_state": observations[max(move_start_index, move_end_index - 1)].motion_state,
                            "current_state": move_end_obs.motion_state,
                            "min_static_frames": self.move_end_min_static_frames,
                        },
                        "displacement_evidence": {
                            "baseline_frame": start_obs.frame_id,
                            "current_frame": move_end_obs.frame_id,
                            "displacement_px": round(displacement_px, 3),
                            "threshold_px": self.relocated_displacement_px,
                        },
                        "tracked_object_id": move_end_obs.track_id,
                    },
                    result={"movement_phase_ended": True},
                )
            )

        if displacement_px >= self.relocated_displacement_px and move_frames >= self.relocated_min_frames:
            events.append(
                GuidedTaskEvent(
                    event_id="guided_event_00003",
                    session_id=session_id,
                    event_type="cup_relocated",
                    start_frame=move_start_obs.frame_id,
                    end_frame=move_end_obs.frame_id,
                    start_time_ms=move_start_obs.timestamp_ms,
                    end_time_ms=move_end_obs.timestamp_ms,
                    target_object=target_object,
                    participants=[{"role": "target_object", **target_object}],
                    evidence={
                        "motion_evidence": {
                            "moving_frame_count": move_frames,
                            "min_required_frames": self.relocated_min_frames,
                        },
                        "displacement_evidence": {
                            "start_center_xy": [round(move_start_obs.center_xy[0], 3), round(move_start_obs.center_xy[1], 3)],
                            "end_center_xy": [round(move_end_obs.center_xy[0], 3), round(move_end_obs.center_xy[1], 3)],
                            "displacement_px": round(displacement_px, 3),
                            "threshold_px": self.relocated_displacement_px,
                        },
                        "tracked_object_id": move_end_obs.track_id,
                    },
                    result={"relocated": True},
                )
            )

        summary.update(
            {
                "move_start_frame": move_start_obs.frame_id,
                "move_end_frame": move_end_obs.frame_id,
                "move_frame_count": move_frames,
                "total_displacement_px": round(displacement_px, 3),
                "event_types": [event.event_type for event in events],
            }
        )
        return events, summary

    def _smoothed_observations(self, observations: list[CupObservation]) -> list[CupObservation]:
        if not observations:
            return observations

        smoothed: list[CupObservation] = []
        for index, observation in enumerate(observations):
            window = observations[max(0, index - self.stabilization_window_frames + 1): index + 1]
            center_x = sum(item.center_xy[0] for item in window) / len(window)
            center_y = sum(item.center_xy[1] for item in window) / len(window)
            smoothed.append(
                CupObservation(
                    frame_id=observation.frame_id,
                    timestamp_ms=observation.timestamp_ms,
                    track_id=observation.track_id,
                    class_name=observation.class_name,
                    center_xy=(center_x, center_y),
                    bbox_xyxy=observation.bbox_xyxy,
                    motion_state=observation.motion_state,
                    confidence=observation.confidence,
                )
            )
        return smoothed

    def _extract_best_cup_track(self, frames: list[dict[str, Any]]) -> list[CupObservation]:
        per_track: dict[int, list[CupObservation]] = {}
        for frame in frames:
            frame_id = int(frame.get("frame_id", -1))
            timestamp_ms = float(frame.get("timestamp_ms", 0.0))
            for obj in frame.get("objects", []):
                if str(obj.get("class_name", "")).lower() != "cup":
                    continue
                track_id = int(obj.get("track_id", -1))
                if track_id < 0:
                    continue
                center = obj.get("center_xy") or [0.0, 0.0]
                per_track.setdefault(track_id, []).append(
                    CupObservation(
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        track_id=track_id,
                        class_name=str(obj.get("class_name", "cup")),
                        center_xy=(float(center[0]), float(center[1])),
                        bbox_xyxy=[float(value) for value in obj.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])],
                        motion_state=str(obj.get("object_state", {}).get("motion_state", "unknown")),
                        confidence=float(obj.get("confidence", 0.0)),
                    )
                )
        if not per_track:
            return []
        best_track_id = max(
            per_track,
            key=lambda track_id: (len(per_track[track_id]), sum(item.confidence for item in per_track[track_id])),
        )
        return sorted(per_track[best_track_id], key=lambda item: item.frame_id)

    def _find_move_start_index(self, observations: list[CupObservation]) -> int | None:
        baseline = observations[0].center_xy
        moving_run = 0
        for index, observation in enumerate(observations):
            if observation.motion_state == "moving":
                moving_run += 1
            else:
                moving_run = 0
                if observation.motion_state == "static":
                    baseline = observation.center_xy
                continue

            if moving_run < self.move_start_min_frames:
                continue
            displacement_px = _distance(baseline, observation.center_xy)
            if displacement_px < self.move_start_displacement_px:
                continue
            return max(0, index - moving_run + 1)
        return None

    def _find_move_end_index(
        self,
        observations: list[CupObservation],
        move_start_index: int,
    ) -> int | None:
        static_run = 0
        for index in range(move_start_index + 1, len(observations)):
            observation = observations[index]
            if observation.motion_state == "static":
                static_run += 1
            else:
                static_run = 0
            if static_run >= self.move_end_min_static_frames:
                return index
        return None


def _distance(lhs: tuple[float, float], rhs: tuple[float, float]) -> float:
    return ((lhs[0] - rhs[0]) ** 2 + (lhs[1] - rhs[1]) ** 2) ** 0.5
