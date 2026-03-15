from offline_pipeline_v3.target_grounding.task_target_config import get_task_target_spec
from offline_pipeline_v3.target_grounding.target_lock_builder import build_target_locks


def test_target_lock_prefers_task_target():
    task = get_task_target_spec("pick_cup")
    locks = build_target_locks(
        [
            {
                "frame_idx": 1,
                "timestamp_ms": 100.0,
                "target_lock_confidence": 0.72,
                "best_target_candidate": {"class_name": task.target_object},
                "background_candidates": [{"class_name": "keyboard"}],
            }
        ],
        min_lock_confidence=0.55,
    )
    assert locks[0]["target_lock_state"] == "locked"
    assert locks[0]["task_target_label"] == "cup"
