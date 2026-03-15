"""Hand-object proximity and contact proxy builder."""

from __future__ import annotations

from dataclasses import dataclass

from embodied_data_demo.hand.hand_types import HandObjectContact, HandPose
from embodied_data_demo.tracking.track_types import TrackedObject


@dataclass
class HandContactProxyConfig:
    """Configuration for hand-object contact proxy states."""

    near_threshold_px: float = 120.0
    probable_contact_threshold_px: float = 65.0
    sustained_contact_frames: int = 3


class HandContactProxy:
    """Build simple distance-based hand-object contact proxy records."""

    def __init__(self, config: HandContactProxyConfig) -> None:
        self.config = config
        self._contact_streaks: dict[tuple[str, int], int] = {}

    def update(
        self,
        *,
        hands: list[HandPose],
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandObjectContact]:
        contacts: list[HandObjectContact] = []
        confirmed_objects = [
            item
            for item in tracked_objects
            if item.track_id >= 0 and str(item.class_name).lower() not in {"person", "hand"}
        ]
        visible_pairs: set[tuple[str, int]] = set()

        for hand in hands:
            for tracked_object in confirmed_objects:
                distance_px = self._center_distance(hand.bbox_xyxy, tracked_object.bbox_xyxy)
                pair_key = (hand.hand_id, tracked_object.track_id)
                state = self._state_from_distance(distance_px)
                if state in {"probable_contact", "sustained_contact"}:
                    self._contact_streaks[pair_key] = self._contact_streaks.get(pair_key, 0) + 1
                elif state == "near":
                    self._contact_streaks[pair_key] = 0
                else:
                    self._contact_streaks.pop(pair_key, None)
                duration = self._contact_streaks.get(pair_key, 0)
                if duration >= self.config.sustained_contact_frames:
                    state = "sustained_contact"
                distance_score = max(0.0, 1.0 - distance_px / max(self.config.near_threshold_px, 1.0))
                contacts.append(
                    HandObjectContact(
                        hand_id=hand.hand_id,
                        object_track_id=tracked_object.track_id,
                        object_class_name=tracked_object.class_name,
                        distance_score=round(distance_score, 6),
                        contact_state=state,
                        contact_duration=duration,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                    )
                )
                visible_pairs.add(pair_key)

        for pair_key in list(self._contact_streaks.keys()):
            if pair_key not in visible_pairs:
                self._contact_streaks.pop(pair_key, None)

        return contacts

    def reset(self) -> None:
        self._contact_streaks.clear()

    def _state_from_distance(self, distance_px: float) -> str:
        if distance_px <= self.config.probable_contact_threshold_px:
            return "probable_contact"
        if distance_px <= self.config.near_threshold_px:
            return "near"
        return "far"

    @staticmethod
    def _center_distance(lhs_bbox_xyxy: list[float], rhs_bbox_xyxy: list[float]) -> float:
        lhs_center_x = (lhs_bbox_xyxy[0] + lhs_bbox_xyxy[2]) / 2.0
        lhs_center_y = (lhs_bbox_xyxy[1] + lhs_bbox_xyxy[3]) / 2.0
        rhs_center_x = (rhs_bbox_xyxy[0] + rhs_bbox_xyxy[2]) / 2.0
        rhs_center_y = (rhs_bbox_xyxy[1] + rhs_bbox_xyxy[3]) / 2.0
        return float(((lhs_center_x - rhs_center_x) ** 2 + (lhs_center_y - rhs_center_y) ** 2) ** 0.5)
