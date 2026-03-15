"""Short reusable prompt/template constants for collection guidance."""

from __future__ import annotations


TEMPLATE_MESSAGES = {
    "persistent_low_quality": "当前画面持续影响采集质量，请暂停调整一下位置。",
    "quality_focus_visibility_low": "请让操作手和任务对象保持可见。",
    "quality_sharpness_low": "请保持操作区域尽量清晰。",
    "task_focus_missing": "请让关键工具和操作对象保持在画面中。",
    "task_drift_risk": "请继续围绕当前任务操作。",
    "hand_missing": "请让操作手和任务对象保持可见。",
    "narration_too_sparse": "请简要说明你当前在做哪一步。",
    "narration_stage_missing": "请补一句这一步的目的或阶段。",
    "narration_keep_alive": "请边操作边简要说明当前动作。",
}
