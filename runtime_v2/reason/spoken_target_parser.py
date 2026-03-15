"""Task-focused spoken target parsing."""

from __future__ import annotations

from dataclasses import dataclass

from runtime_v2.tasking.task_target_config import DEFAULT_OBJECT_ALIASES, TaskTargetSpec, canonicalize_label


IMPLICIT_TARGET_HINTS = ("这个", "这个杯", "它", "先这样", "我先这样", "我拿这个", "先拿这个", "先把这个")


@dataclass(frozen=True)
class SpokenTargetParse:
    """Structured spoken target interpretation for one utterance."""

    spoken_target: str
    explicitness: str
    matches_task_target: bool
    explicit_object_name: str | None = None

    @property
    def spoken_label(self) -> str | None:
        return self.explicit_object_name or (self.spoken_target if self.spoken_target not in {"unknown", "other_explicit"} else None)


class SpokenTargetParser:
    """Parse spoken target references with task target bias."""

    def parse(self, utterance: str, task_spec: TaskTargetSpec) -> SpokenTargetParse:
        text = utterance.strip().lower()
        if not text:
            return SpokenTargetParse(spoken_target="unknown", explicitness="none", matches_task_target=False)

        if self._mentions_canonical(text, task_spec.target_object):
            return SpokenTargetParse(
                spoken_target=task_spec.target_object,
                explicitness="explicit",
                matches_task_target=True,
                explicit_object_name=task_spec.target_object,
            )

        for background in task_spec.background_objects:
            background_norm = canonicalize_label(background)
            if background_norm and self._mentions_canonical(text, background_norm):
                return SpokenTargetParse(
                    spoken_target="other_explicit",
                    explicitness="explicit",
                    matches_task_target=False,
                    explicit_object_name=background_norm,
                )

        for canonical_name, aliases in DEFAULT_OBJECT_ALIASES.items():
            if canonical_name == task_spec.target_object:
                continue
            if canonical_name in task_spec.background_object_set:
                continue
            if any(alias and alias.lower() in text for alias in aliases):
                return SpokenTargetParse(
                    spoken_target="other_explicit",
                    explicitness="explicit",
                    matches_task_target=False,
                    explicit_object_name=canonical_name,
                )

        if any(hint in text for hint in IMPLICIT_TARGET_HINTS):
            return SpokenTargetParse(
                spoken_target=task_spec.target_object,
                explicitness="implicit",
                matches_task_target=True,
                explicit_object_name=task_spec.target_object,
            )

        return SpokenTargetParse(spoken_target="unknown", explicitness="none", matches_task_target=False)

    @staticmethod
    def _mentions_canonical(text: str, canonical_name: str) -> bool:
        aliases = DEFAULT_OBJECT_ALIASES.get(canonical_name, ())
        if canonical_name and canonical_name.lower() in text:
            return True
        return any(alias and alias.lower() in text for alias in aliases)
