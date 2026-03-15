"""Task template prior for the standalone guided pick-cup test."""

from __future__ import annotations


def get_guided_pick_cup_task_template() -> dict:
    """Return the fixed task prior used only by guided_pick_cup_voice_test."""

    return {
        "task_name": "pick_and_move_cup",
        "display_name": "Pick and Move Cup",
        "expected_steps": [
            "state_goal",
            "pick_up_cup",
            "move_cup",
            "state_result",
        ],
        "expected_actions": ["pick_up", "move", "place"],
        "expected_success_criteria": [
            "cup displaced from initial location",
            "cup stable at target position",
        ],
        "expected_goal_keywords": ["拿", "取", "杯", "杯子"],
        "expected_result_keywords": ["移", "放", "完成", "好了", "过去"],
    }
