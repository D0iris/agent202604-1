"""Frame-level relation construction from tracked objects and events."""

from __future__ import annotations

from itertools import combinations

from embodied_data_demo.relations.relation_rules import (
    build_contact_relation,
    build_spatial_relations,
    build_support_relation,
)
from embodied_data_demo.relations.relation_types import Relation
from embodied_data_demo.tracking.track_types import TrackedObject


class RelationBuilder:
    """Build relations for the current frame without mutating tracker state."""

    def __init__(
        self,
        *,
        contact_iou_threshold: float,
        contact_center_distance_threshold: float,
        near_distance_threshold_px: float,
    ) -> None:
        self.contact_iou_threshold = float(contact_iou_threshold)
        self.contact_center_distance_threshold = float(contact_center_distance_threshold)
        self.near_distance_threshold_px = float(near_distance_threshold_px)
        self._records: list[dict] = []

    def build(
        self,
        *,
        session_id: str,
        frame_id: int,
        timestamp_ms: float,
        tracked_objects: list[TrackedObject],
    ) -> dict:
        """Return one frame-level relation record."""

        relations: list[Relation] = []
        confirmed_objects = [item for item in tracked_objects if item.track_id >= 0]
        for first_object, second_object in combinations(confirmed_objects, 2):
            contact_relation = build_contact_relation(
                first_object,
                second_object,
                contact_iou_threshold=self.contact_iou_threshold,
                contact_center_distance_threshold=self.contact_center_distance_threshold,
            )
            if contact_relation is not None:
                relations.append(contact_relation)
                relations.append(
                    Relation(
                        relation_type=contact_relation.relation_type,
                        subject_track_id=contact_relation.object_track_id,
                        subject_class_name=contact_relation.object_class_name,
                        object_track_id=contact_relation.subject_track_id,
                        object_class_name=contact_relation.subject_class_name,
                        confidence=contact_relation.confidence,
                        evidence=dict(contact_relation.evidence),
                    )
                )
            support_relation = build_support_relation(first_object, second_object)
            if support_relation is not None:
                relations.append(support_relation)
            relations.extend(
                build_spatial_relations(
                    first_object,
                    second_object,
                    near_distance_threshold_px=self.near_distance_threshold_px,
                )
            )

        record = {
            "session_id": session_id,
            "frame_id": frame_id,
            "timestamp_ms": round(timestamp_ms, 3),
            "relations": relations,
        }
        self._records.append(record)
        return record

    def records(self) -> list[dict]:
        """Return cached frame-level relation records."""

        return list(self._records)
