"""Template-based feedback responder."""

from __future__ import annotations

from runtime_v2.events.event_types import RuntimeEvent
from shared.prompt_templates import TEMPLATE_MESSAGES


ISSUE_PRIORITY_ORDER = (
    "persistent_low_quality",
    "task_drift_risk",
    "task_focus_missing",
    "hand_missing",
    "narration_too_sparse",
)


class TemplateResponder:
    """Map low-rate events to short guidance templates."""

    def select_issue(self, event: RuntimeEvent) -> str | None:
        issue_key = str(event.summary.get("issue_key", "")).strip()
        if issue_key in TEMPLATE_MESSAGES:
            return issue_key
        for key in ISSUE_PRIORITY_ORDER:
            if key == issue_key:
                return key
        return None

    def render(self, event: RuntimeEvent) -> tuple[str, str] | None:
        key = self.select_issue(event)
        if key is None:
            return None
        message = TEMPLATE_MESSAGES.get(key)
        if not message:
            return None
        return key, message

    def render_issue(self, issue_key: str) -> str | None:
        return TEMPLATE_MESSAGES.get(issue_key)
