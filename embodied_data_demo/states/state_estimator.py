"""Object state estimation using simple per-track history and rule-based heuristics."""

from __future__ import annotations

from dataclasses import dataclass, field

from embodied_data_demo.states.state_rules import (
    bbox_center_xy,
    infer_motion_state,
    infer_pose_state,
    infer_semantic_state,
    infer_track_state,
    infer_visibility,
)
from embodied_data_demo.tracking.track_types import TrackedObject


@dataclass
class ObjectStateEstimator:
    """Assign structured object_state dictionaries to tracked objects."""

    enable_object_state: bool = True
    _center_history: dict[int, tuple[float, float]] = field(default_factory=dict)

    def estimate(
        self,
        tracked_objects: list[TrackedObject],
        frame_shape: tuple[int, int, int],
    ) -> list[TrackedObject]:
        """Attach state dictionaries to the current tracked objects."""

        for tracked_object in tracked_objects:
            current_center = bbox_center_xy(tracked_object.bbox_xyxy)
            previous_center = self._center_history.get(tracked_object.track_id)

            if self.enable_object_state:
                motion_state = infer_motion_state(previous_center, current_center, tracked_object.bbox_xyxy)
                visibility_info = infer_visibility(
                    tracked_object.mask,
                    tracked_object.bbox_xyxy,
                    frame_shape,
                )
                track_state = infer_track_state(tracked_object.is_confirmed, currently_visible=True)
                pose_state = infer_pose_state(
                    tracked_object.class_name,
                    tracked_object.bbox_xyxy,
                    tracked_object.mask,
                )
                semantic_state = infer_semantic_state(
                    tracked_object.class_name,
                    tracked_object.bbox_xyxy,
                    tracked_object.mask,
                )
            else:
                motion_state = "unknown"
                visibility_info = {
                    "visibility_state": "unknown",
                    "occluded": False,
                    "truncated": False,
                }
                track_state = infer_track_state(tracked_object.is_confirmed, currently_visible=True)
                pose_state = "unknown"
                semantic_state = "unknown"

            tracked_object.object_state = {
                "motion_state": motion_state,
                "visibility_state": visibility_info["visibility_state"],
                "track_state": track_state,
                "pose_state": pose_state,
                "semantic_state": semantic_state,
                "occluded": bool(visibility_info["occluded"]),
                "truncated": bool(visibility_info["truncated"]),
            }

            if tracked_object.track_id >= 0:
                self._center_history[tracked_object.track_id] = current_center

        return tracked_objects

    def reset(self) -> None:
        """Reset cached per-track history."""

        self._center_history.clear()
