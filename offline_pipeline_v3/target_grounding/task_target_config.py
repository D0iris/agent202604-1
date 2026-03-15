"""Task target config for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import dataclass

from runtime_v2.tasking.task_target_config import DEFAULT_OBJECT_ALIASES


TASK_TARGET_CONFIG = {
    "pick_cup": {
        "target_object": "cup",
        "allowed_aliases": ["cup", "mug", "glass", "杯", "杯子", "马克杯", "玻璃杯", "水杯"],
        "background_objects": ["keyboard", "laptop", "monitor", "desk", "screen", "mouse"],
        "required_actions": ["approach", "contact", "grasp_or_pick"],
        "optional_actions": ["lift", "move", "place"],
    }
}


@dataclass(frozen=True)
class TaskTargetSpec:
    task_id: str
    target_object: str
    allowed_aliases: tuple[str, ...]
    background_objects: tuple[str, ...]
    required_actions: tuple[str, ...]
    optional_actions: tuple[str, ...]

    @property
    def allowed_alias_set(self) -> set[str]:
        return {canonicalize_label(item) for item in self.allowed_aliases if canonicalize_label(item)}

    @property
    def background_object_set(self) -> set[str]:
        return {canonicalize_label(item) for item in self.background_objects if canonicalize_label(item)}


def canonicalize_label(label: str | None) -> str | None:
    if not label:
        return None
    lowered = str(label).strip().lower()
    if not lowered:
        return None
    for canonical, aliases in DEFAULT_OBJECT_ALIASES.items():
        if lowered == canonical or lowered in aliases:
            return canonical
    return lowered


def get_task_target_spec(task_id: str) -> TaskTargetSpec:
    payload = TASK_TARGET_CONFIG.get(task_id)
    if payload is None:
        raise KeyError(f"Unknown offline_pipeline_v3 task target config: {task_id}")
    return TaskTargetSpec(
        task_id=task_id,
        target_object=str(payload["target_object"]),
        allowed_aliases=tuple(str(item) for item in payload.get("allowed_aliases", [])),
        background_objects=tuple(str(item) for item in payload.get("background_objects", [])),
        required_actions=tuple(str(item) for item in payload.get("required_actions", [])),
        optional_actions=tuple(str(item) for item in payload.get("optional_actions", [])),
    )


__all__ = ["TASK_TARGET_CONFIG", "TaskTargetSpec", "canonicalize_label", "get_task_target_spec"]
