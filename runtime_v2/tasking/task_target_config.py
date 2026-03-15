"""Canonical object labels shared by realtime task profiles."""

from __future__ import annotations

from dataclasses import dataclass

from runtime_v2.tasking.task_profiles import TaskProfile, get_task_profile


DEFAULT_OBJECT_ALIASES: dict[str, tuple[str, ...]] = {
    "cup": ("cup", "mug", "glass", "杯", "杯子", "马克杯", "玻璃杯", "水杯"),
    "plate": ("plate", "盘", "盘子"),
    "bowl": ("bowl", "碗"),
    "sponge": ("sponge", "海绵", "清洁海绵"),
    "sink": ("sink", "水槽"),
    "faucet": ("faucet", "水龙头"),
    "broom": ("broom", "扫把"),
    "dustpan": ("dustpan", "簸箕"),
    "floor_area": ("floor", "floor_area", "地面", "地板"),
    "trash": ("trash", "垃圾"),
    "keyboard": ("keyboard", "键盘"),
    "laptop": ("laptop", "电脑", "笔记本", "笔记本电脑"),
    "monitor": ("monitor", "显示器", "屏幕"),
    "desk": ("desk", "桌", "桌子"),
    "screen": ("screen", "屏幕"),
    "mouse": ("mouse", "鼠标"),
    "chair": ("chair", "椅子"),
    "table": ("table", "桌", "桌子"),
    "tv": ("tv", "电视"),
    "sofa": ("sofa", "沙发"),
}


@dataclass(frozen=True)
class TaskTargetSpec:
    """Backward-compatible task-level target spec built from task profiles."""

    task_id: str
    target_object: str
    allowed_aliases: tuple[str, ...]
    required_actions: tuple[str, ...]
    optional_actions: tuple[str, ...]
    background_objects: tuple[str, ...]

    @property
    def allowed_alias_set(self) -> set[str]:
        return {canonicalize_label(item) for item in self.allowed_aliases if canonicalize_label(item)}

    @property
    def background_object_set(self) -> set[str]:
        return {canonicalize_label(item) for item in self.background_objects if canonicalize_label(item)}


def canonicalize_label(label: str | None) -> str | None:
    """Normalize detector/ASR labels into a small canonical vocabulary."""

    if not label:
        return None
    lowered = str(label).strip().lower()
    if not lowered:
        return None
    for canonical, aliases in DEFAULT_OBJECT_ALIASES.items():
        if lowered == canonical or lowered in aliases:
            return canonical
    return lowered


def profile_focus_aliases(profile: TaskProfile) -> tuple[str, ...]:
    """Expand the task profile focus set into detector/ASR aliases."""

    aliases: list[str] = []
    for name in profile.focus_objects:
        aliases.append(name)
        aliases.extend(DEFAULT_OBJECT_ALIASES.get(name, ()))
    return tuple(dict.fromkeys(item for item in aliases if item))


def get_task_target_spec(task_id: str) -> TaskTargetSpec:
    """Return a backward-compatible task target spec for one task."""

    profile = get_task_profile(task_id)
    focus_aliases = profile_focus_aliases(profile)
    primary = canonicalize_label(profile.focus_objects[0]) or profile.focus_objects[0]
    return TaskTargetSpec(
        task_id=profile.task_id,
        target_object=primary,
        allowed_aliases=focus_aliases,
        required_actions=tuple(profile.stage_hints[:2]),
        optional_actions=tuple(profile.stage_hints[2:]),
        background_objects=tuple(profile.background_objects),
    )
