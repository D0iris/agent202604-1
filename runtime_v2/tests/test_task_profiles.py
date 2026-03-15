from runtime_v2.tasking.task_profiles import get_task_profile
from runtime_v2.tasking.target_object_tracker import TargetObjectTracker
from shared.schemas import DetectorObservation, DetectedObject, HandObservation, HandPose


def test_task_profiles_include_complex_tasks():
    assert get_task_profile("wash_dishes").focus_objects
    assert get_task_profile("sweep_floor").focus_objects


def test_focus_tracker_prefers_focus_objects_over_background():
    tracker = TargetObjectTracker()
    profile = get_task_profile("wash_dishes")
    detector_observation = DetectorObservation(
        ts_ms=1000.0,
        frame_id=1,
        focus_objects_seen=["plate", "sink"],
        background_objects_seen=["table"],
        focus_presence_score=0.88,
        primary_focus_candidate="plate",
        detector_conf_summary={"plate": 0.88, "table": 0.95},
        focus_detections=[
            DetectedObject(class_name="plate", confidence=0.88, bbox_xyxy=(10, 10, 120, 120)),
            DetectedObject(class_name="sink", confidence=0.66, bbox_xyxy=(160, 10, 300, 180)),
        ],
        background_detections=[DetectedObject(class_name="table", confidence=0.95, bbox_xyxy=(0, 200, 400, 400))],
    )
    hand_observation = HandObservation(
        ts_ms=1000.0,
        frame_id=1,
        left_hand_visible=True,
        right_hand_visible=False,
        any_hand_visible=True,
        hand_near_focus_object=True,
        two_hand_state="single_active",
        hand_poses=[HandPose(hand_id="left_0", bbox_xyxy=(0, 0, 80, 80), confidence=0.9)],
    )
    result = tracker.track(
        detector_observation=detector_observation,
        hand_observation=hand_observation,
        task_profile=profile,
    )
    assert result.primary_focus_candidate == "plate"
    assert result.focus_lock_state == "stable"
