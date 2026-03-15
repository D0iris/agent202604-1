from runtime_v2.events.event_types import Priority, RuntimeEvent
from runtime_v2.guidance.llm_responder import should_call_llm


def test_llm_policy_requires_repeated_template_attempts():
    assert not should_call_llm("task_drift_risk", template_attempts=1, priority="high", confidence=0.9)
    assert should_call_llm("task_drift_risk", template_attempts=2, priority="high", confidence=0.9)


def test_runtime_event_shape_is_small_summary():
    event = RuntimeEvent(
        event_id="evt_1",
        ts_ms=1000.0,
        event_type="task_focus_event",
        priority=Priority.HIGH,
        task_id="sweep_floor",
        summary={"issue_key": "task_focus_missing", "focus_visible_ratio": 0.2},
    )
    assert event.summary["issue_key"] == "task_focus_missing"
