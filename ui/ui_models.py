"""Qt UI-facing models for the preview window."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PreviewSummaryModel:
    """Compact textual summary shown next to the preview frame."""

    session_id: str = "-"
    frame_id: str = "-"
    timestamp: str = "-"
    object_label: str = "-"
    action_label: str = "-"
    hand_status: str = "-"
    utterance_summary: str = "-"
    reasoning_summary: str = "-"
    latency_summary: str = "-"
    warning_summary: str = "-"
    stage_summary: str = "-"


@dataclass(slots=True)
class PreviewDisplayModel:
    """Fully formatted preview model ready for Qt widgets."""

    qimage: object | None = None
    summary: PreviewSummaryModel = field(default_factory=PreviewSummaryModel)
