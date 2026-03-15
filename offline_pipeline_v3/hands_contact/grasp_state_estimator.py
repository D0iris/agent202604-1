"""Map contact state into grasp-style state for action segmentation."""

from __future__ import annotations


def estimate_grasp_state(contact_record: dict) -> str:
    state = str(contact_record.get("target_contact_state", "none"))
    if state == "grasp_like":
        return "grasp_or_pick"
    if state == "touch":
        return "touch"
    if state == "near":
        return "approach"
    return "idle"
