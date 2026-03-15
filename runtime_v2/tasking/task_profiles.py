"""Task profiles for online collection control."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskProfile:
    """Online control profile for one task family."""

    task_id: str
    focus_objects: tuple[str, ...]
    tool_objects: tuple[str, ...] = ()
    background_objects: tuple[str, ...] = ()
    stage_hints: tuple[str, ...] = ()
    narration_keywords: tuple[str, ...] = ()

    @property
    def focus_set(self) -> set[str]:
        return set(self.focus_objects)

    @property
    def background_set(self) -> set[str]:
        return set(self.background_objects)

    @property
    def narrative_hint_set(self) -> set[str]:
        return set(self.narration_keywords) | set(self.stage_hints) | set(self.focus_objects) | set(self.tool_objects)


TASK_PROFILES: dict[str, TaskProfile] = {
    "pick_cup": TaskProfile(
        task_id="pick_cup",
        focus_objects=("cup", "mug", "glass"),
        background_objects=("keyboard", "laptop", "monitor", "desk", "screen", "mouse"),
        stage_hints=("prepare", "pick", "move", "place"),
        narration_keywords=("杯", "杯子", "拿", "移动", "放"),
    ),
    "wash_dishes": TaskProfile(
        task_id="wash_dishes",
        focus_objects=("plate", "bowl", "cup", "sponge", "sink", "faucet"),
        tool_objects=("sponge",),
        background_objects=("keyboard", "laptop", "monitor", "chair", "table"),
        stage_hints=("prepare", "wash", "rinse", "place"),
        narration_keywords=("盘子", "碗", "杯子", "海绵", "水槽", "水龙头", "洗", "冲", "放"),
    ),
    "sweep_floor": TaskProfile(
        task_id="sweep_floor",
        focus_objects=("broom", "dustpan", "floor_area", "trash"),
        tool_objects=("broom", "dustpan"),
        background_objects=("tv", "sofa", "table", "laptop", "chair"),
        stage_hints=("prepare", "sweep", "collect", "finish"),
        narration_keywords=("扫把", "簸箕", "地面", "垃圾", "扫", "收", "清理"),
    ),
}


def get_task_profile(task_id: str) -> TaskProfile:
    """Return a known online task profile."""

    profile = TASK_PROFILES.get(task_id)
    if profile is None:
        raise KeyError(f"Unknown task profile: {task_id}")
    return profile
