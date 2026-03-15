from runtime_v2.events.event_aggregator import EventAggregator
from runtime_v2.events.event_types import Priority
from runtime_v2.rules.rule_types import RuleSignal, TaskRailAssessment
from shared.schemas import FocusState, ObservationSnapshot, QualityState


def _assessment(ts_ms: float, signal: RuleSignal) -> TaskRailAssessment:
    focus_state = FocusState(
        task_id="wash_dishes",
        ts_ms=ts_ms,
        focus_objects_present=["plate"],
        primary_focus_candidate="plate",
        focus_lock_state="stable",
        focus_lock_confidence=0.9,
    )
    quality_state = QualityState(
        ts_ms=ts_ms,
        window_ms=2000,
        low_sharpness_ratio=0.6,
        focus_visible_ratio=0.3,
        hand_visible_ratio=0.4,
        audio_usable_ratio=0.8,
        quality_state="warning",
    )
    return TaskRailAssessment(
        ts_ms=ts_ms,
        task_id="wash_dishes",
        focus_state=focus_state,
        quality_state=quality_state,
        recent_transcript_summary="正在洗盘子",
        final_transcripts=[],
        signals=[signal],
        observation=ObservationSnapshot(ts_ms=ts_ms, task_id="wash_dishes", frame_id=1),
    )


def test_event_aggregator_deduplicates_same_signal_within_window():
    aggregator = EventAggregator(dedupe_window_ms=4000, default_ttl_ms=6000)
    signal = RuleSignal(
        key="persistent_low_quality",
        category="quality_event",
        priority=Priority.HIGH,
        confidence=0.9,
        summary={"issue_key": "persistent_low_quality"},
    )
    events_a = aggregator.aggregate(_assessment(1000.0, signal))
    events_b = aggregator.aggregate(_assessment(2000.0, signal))
    assert len(events_a) == 1
    assert len(events_b) == 0
