"""Detect short focus shifts instead of collapsing all quality issues into blur."""

from __future__ import annotations


def classify_quality_states(
    sharpness_values: list[float],
    *,
    low_threshold: float,
    recover_threshold: float,
    recover_frames: int = 2,
) -> list[dict]:
    records: list[dict] = []
    total = len(sharpness_values)
    for index, value in enumerate(sharpness_values):
        low = value < low_threshold
        left_window = sharpness_values[max(0, index - recover_frames) : index]
        right_window = sharpness_values[index + 1 : min(total, index + 1 + recover_frames)]
        left_recovered = any(item >= recover_threshold for item in left_window)
        right_recovered = any(item >= recover_threshold for item in right_window)
        focus_shift = low and left_recovered and right_recovered
        persistent = low and not focus_shift and not right_recovered and value < low_threshold * 0.75
        records.append(
            {
                "low_sharpness": bool(low),
                "possible_focus_shift": bool(focus_shift),
                "persistent_unusable": bool(persistent),
                "sharpness_value": round(float(value), 4),
            }
        )
    return records
