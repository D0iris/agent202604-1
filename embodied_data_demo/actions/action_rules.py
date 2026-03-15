"""Action abstraction helpers built on top of structured event records."""

from __future__ import annotations

from typing import Any


ACTOR_CLASSES = {"person", "hand"}


def is_actor_class(class_name: str) -> bool:
    return class_name in ACTOR_CLASSES


def extract_agent_object_pair(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Resolve an agent/object pair from event participants."""

    participants = list(event.get("participants", []))
    actor_candidate = None
    object_candidate = None
    for participant in participants:
        role = str(participant.get("role", ""))
        class_name = str(participant.get("class_name", "object"))
        if role == "actor" or is_actor_class(class_name):
            actor_candidate = participant
        elif role in {"object", "target"}:
            object_candidate = participant
        elif object_candidate is None:
            object_candidate = participant

    if actor_candidate is None or object_candidate is None:
        return None
    return actor_candidate, object_candidate
