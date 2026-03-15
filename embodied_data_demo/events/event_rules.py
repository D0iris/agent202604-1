"""First-pass event rule functions with debounce-friendly inputs."""

from __future__ import annotations


def bbox_iou(first_bbox_xyxy: list[float], second_bbox_xyxy: list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in first_bbox_xyxy]
    bx1, by1, bx2, by2 = [float(value) for value in second_bbox_xyxy]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denominator = area_a + area_b - inter_area
    if denominator <= 0.0:
        return 0.0
    return inter_area / denominator


def center_distance(first_bbox_xyxy: list[float], second_bbox_xyxy: list[float]) -> float:
    first_center_x = (float(first_bbox_xyxy[0]) + float(first_bbox_xyxy[2])) / 2.0
    first_center_y = (float(first_bbox_xyxy[1]) + float(first_bbox_xyxy[3])) / 2.0
    second_center_x = (float(second_bbox_xyxy[0]) + float(second_bbox_xyxy[2])) / 2.0
    second_center_y = (float(second_bbox_xyxy[1]) + float(second_bbox_xyxy[3])) / 2.0
    return ((first_center_x - second_center_x) ** 2 + (first_center_y - second_center_y) ** 2) ** 0.5


def is_contact_condition(
    first_bbox_xyxy: list[float],
    second_bbox_xyxy: list[float],
    contact_iou_threshold: float,
    contact_center_distance_threshold: float,
) -> bool:
    return (
        bbox_iou(first_bbox_xyxy, second_bbox_xyxy) >= contact_iou_threshold
        or center_distance(first_bbox_xyxy, second_bbox_xyxy) <= contact_center_distance_threshold
    )


def is_suspected_id_switch_candidate(
    old_class_name: str,
    new_class_name: str,
    old_bbox_xyxy: list[float],
    new_bbox_xyxy: list[float],
    center_distance_px: float,
    iou_threshold: float,
) -> bool:
    if old_class_name != new_class_name:
        return False
    if not old_bbox_xyxy or not new_bbox_xyxy:
        return False
    return (
        center_distance(old_bbox_xyxy, new_bbox_xyxy) <= center_distance_px
        or bbox_iou(old_bbox_xyxy, new_bbox_xyxy) >= iou_threshold
    )


def detect_enter_event(consecutive_seen: int, min_frames: int, already_emitted: bool) -> bool:
    return not already_emitted and consecutive_seen >= min_frames


def detect_exit_event(consecutive_missing: int, min_frames: int, has_entered: bool) -> bool:
    return has_entered and consecutive_missing >= min_frames


def detect_move_event(stable_motion_mode: str | None, moving_streak: int, min_frames: int) -> bool:
    return stable_motion_mode == "static" and moving_streak >= min_frames


def detect_stop_event(stable_motion_mode: str | None, static_streak: int, min_frames: int) -> bool:
    return stable_motion_mode == "moving" and static_streak >= min_frames


def detect_approach_event(
    distances: list[tuple[int, float]],
    distance_threshold: float,
    min_frames: int,
    already_active: bool,
) -> bool:
    if already_active or len(distances) < min_frames:
        return False

    recent = distances[-min_frames:]
    values = [value for _, value in recent]
    if values[-1] > distance_threshold:
        return False
    return all(values[index] > values[index + 1] for index in range(len(values) - 1))


def detect_contact_event(
    current_iou: float,
    current_distance: float,
    contact_streak: int,
    iou_threshold: float,
    center_distance_threshold: float,
    min_frames: int,
    already_active: bool,
) -> bool:
    if already_active:
        return False
    geometric_contact = current_iou >= iou_threshold or current_distance <= center_distance_threshold
    return geometric_contact and contact_streak >= min_frames


def detect_separate_event(noncontact_streak: int, min_frames: int, contact_active: bool) -> bool:
    return contact_active and noncontact_streak >= min_frames


def detect_pick_event(
    contact_active: bool,
    carrying: bool,
    object_motion_mode: str | None,
    moving_streak: int,
    center_distance: float,
    distance_threshold: float,
    min_frames: int,
) -> bool:
    return (
        contact_active
        and not carrying
        and object_motion_mode == "moving"
        and moving_streak >= min_frames
        and center_distance <= distance_threshold
    )


def detect_place_event(
    carrying: bool,
    object_motion_mode: str | None,
    static_streak: int,
    noncontact_streak: int,
    min_frames: int,
) -> bool:
    return (
        carrying
        and object_motion_mode == "static"
        and static_streak >= min_frames
        and noncontact_streak >= min_frames
    )
