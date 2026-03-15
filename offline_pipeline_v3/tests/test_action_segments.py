from offline_pipeline_v3.motion_actions.action_segment_builder import build_action_segments


def test_action_segment_builder_keeps_task_target_object():
    segments = build_action_segments(
        session_id="s1",
        pipeline_version="offline_pipeline_v3",
        task_target_object="cup",
        target_tracks=[
            {"timestamp_ms": 0.0, "track_id": "t1"},
            {"timestamp_ms": 500.0, "track_id": "t1"},
            {"timestamp_ms": 1000.0, "track_id": "t1"},
        ],
        contact_records=[
            {"timestamp_ms": 0.0, "target_contact_state": "near"},
            {"timestamp_ms": 500.0, "target_contact_state": "grasp_like"},
            {"timestamp_ms": 1000.0, "target_contact_state": "grasp_like"},
        ],
        motion_features=[
            {"timestamp_ms": 0.0, "movement_px": 0.0},
            {"timestamp_ms": 500.0, "movement_px": 14.0},
            {"timestamp_ms": 1000.0, "movement_px": 22.0},
        ],
        min_segment_ms=0.0,
        move_threshold_px=18.0,
        lift_threshold_px=12.0,
        acceleration_threshold_px=8.0,
        height_change_threshold_px=10.0,
        iou_drop_threshold=0.35,
    )
    assert segments
    assert all(item["task_target_object"] == "cup" for item in segments)
