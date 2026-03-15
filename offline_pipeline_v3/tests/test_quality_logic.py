from offline_pipeline_v3.quality.acceptance_reporter import build_acceptance_report


def test_quality_acceptance_rejects_persistent_unusable():
    report = build_acceptance_report(
        {
            "session_id": "s1",
            "pipeline_version": "offline_pipeline_v3",
            "task_id": "pick_cup",
            "persistent_unusable_ratio": 0.8,
            "target_lock_ratio": 0.8,
            "required_action_coverage": 0.8,
            "narration_alignment_ratio": 0.8,
            "low_sharpness_ratio": 0.8,
            "possible_focus_shift_ratio": 0.1,
            "quality_failure_reasons": ["persistent unusable quality exceeds 0.65"],
        }
    )
    assert report["acceptance"] == "reject_rerecord"
