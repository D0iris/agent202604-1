"""Heuristic relation rules built from tracked objects and geometry."""

from __future__ import annotations

from embodied_data_demo.events.event_rules import bbox_iou, center_distance, is_contact_condition
from embodied_data_demo.relations.relation_types import Relation
from embodied_data_demo.tracking.track_types import TrackedObject


def build_contact_relation(
    first_object: TrackedObject,
    second_object: TrackedObject,
    *,
    contact_iou_threshold: float,
    contact_center_distance_threshold: float,
) -> Relation | None:
    """Return a contact relation when pair geometry meets the configured threshold."""

    if not is_contact_condition(
        first_object.bbox_xyxy,
        second_object.bbox_xyxy,
        contact_iou_threshold=contact_iou_threshold,
        contact_center_distance_threshold=contact_center_distance_threshold,
    ):
        return None
    return Relation(
        relation_type="contact",
        subject_track_id=first_object.track_id,
        subject_class_name=first_object.class_name,
        object_track_id=second_object.track_id,
        object_class_name=second_object.class_name,
        confidence=0.88,
        evidence={
            "bbox_iou": round(bbox_iou(first_object.bbox_xyxy, second_object.bbox_xyxy), 6),
            "distance_px": round(center_distance(first_object.bbox_xyxy, second_object.bbox_xyxy), 3),
        },
    )


def build_support_relation(
    first_object: TrackedObject,
    second_object: TrackedObject,
    *,
    max_vertical_gap_px: float = 24.0,
    min_horizontal_overlap_ratio: float = 0.3,
) -> Relation | None:
    """Return a support relation when one object appears to rest on another."""

    first_x1, first_y1, first_x2, first_y2 = [float(value) for value in first_object.bbox_xyxy]
    second_x1, second_y1, second_x2, second_y2 = [float(value) for value in second_object.bbox_xyxy]

    first_bottom_to_second_top = abs(first_y2 - second_y1)
    second_bottom_to_first_top = abs(second_y2 - first_y1)
    horizontal_overlap = max(0.0, min(first_x2, second_x2) - max(first_x1, second_x1))
    min_width = max(1.0, min(first_x2 - first_x1, second_x2 - second_x1))
    overlap_ratio = horizontal_overlap / min_width

    if first_y2 <= second_y1 and first_bottom_to_second_top <= max_vertical_gap_px and overlap_ratio >= min_horizontal_overlap_ratio:
        return Relation(
            relation_type="support",
            subject_track_id=first_object.track_id,
            subject_class_name=first_object.class_name,
            object_track_id=second_object.track_id,
            object_class_name=second_object.class_name,
            confidence=0.72,
            evidence={
                "vertical_gap_px": round(first_bottom_to_second_top, 3),
                "horizontal_overlap_ratio": round(overlap_ratio, 6),
            },
        )
    if second_y2 <= first_y1 and second_bottom_to_first_top <= max_vertical_gap_px and overlap_ratio >= min_horizontal_overlap_ratio:
        return Relation(
            relation_type="support",
            subject_track_id=second_object.track_id,
            subject_class_name=second_object.class_name,
            object_track_id=first_object.track_id,
            object_class_name=first_object.class_name,
            confidence=0.72,
            evidence={
                "vertical_gap_px": round(second_bottom_to_first_top, 3),
                "horizontal_overlap_ratio": round(overlap_ratio, 6),
            },
        )
    return None


def build_spatial_relations(
    first_object: TrackedObject,
    second_object: TrackedObject,
    *,
    near_distance_threshold_px: float,
) -> list[Relation]:
    """Return simple left/right/near spatial relations."""

    relations: list[Relation] = []
    first_center_x = (float(first_object.bbox_xyxy[0]) + float(first_object.bbox_xyxy[2])) / 2.0
    second_center_x = (float(second_object.bbox_xyxy[0]) + float(second_object.bbox_xyxy[2])) / 2.0
    pair_distance = center_distance(first_object.bbox_xyxy, second_object.bbox_xyxy)

    if first_center_x < second_center_x:
        relations.append(
            Relation(
                relation_type="left_of",
                subject_track_id=first_object.track_id,
                subject_class_name=first_object.class_name,
                object_track_id=second_object.track_id,
                object_class_name=second_object.class_name,
                confidence=0.7,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )
        relations.append(
            Relation(
                relation_type="right_of",
                subject_track_id=second_object.track_id,
                subject_class_name=second_object.class_name,
                object_track_id=first_object.track_id,
                object_class_name=first_object.class_name,
                confidence=0.7,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )
    else:
        relations.append(
            Relation(
                relation_type="left_of",
                subject_track_id=second_object.track_id,
                subject_class_name=second_object.class_name,
                object_track_id=first_object.track_id,
                object_class_name=first_object.class_name,
                confidence=0.7,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )
        relations.append(
            Relation(
                relation_type="right_of",
                subject_track_id=first_object.track_id,
                subject_class_name=first_object.class_name,
                object_track_id=second_object.track_id,
                object_class_name=second_object.class_name,
                confidence=0.7,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )

    if pair_distance <= near_distance_threshold_px:
        relations.append(
            Relation(
                relation_type="near",
                subject_track_id=first_object.track_id,
                subject_class_name=first_object.class_name,
                object_track_id=second_object.track_id,
                object_class_name=second_object.class_name,
                confidence=0.82,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )
        relations.append(
            Relation(
                relation_type="near",
                subject_track_id=second_object.track_id,
                subject_class_name=second_object.class_name,
                object_track_id=first_object.track_id,
                object_class_name=first_object.class_name,
                confidence=0.82,
                evidence={"distance_px": round(pair_distance, 3)},
            )
        )

    return relations
