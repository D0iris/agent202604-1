"""Load raw, realtime, and offline session artifacts for offline production runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SessionBundle:
    """Resolved paths and loaded realtime artifacts for one session."""

    root: Path
    meta: dict[str, Any]
    realtime_events: list[dict[str, Any]]
    realtime_narration: list[dict[str, Any]]
    realtime_feedback: list[dict[str, Any]]
    raw_video_path: Path | None
    raw_audio_path: Path | None

    @property
    def session_id(self) -> str:
        return self.root.name

    @property
    def speech_events(self) -> list[dict[str, Any]]:
        return [item for item in self.realtime_events if str(item.get("event_type")) == "speech_final"]


def load_session_bundle(session_dir: str | Path) -> SessionBundle:
    """Load one runtime_v2 session with clear raw/realtime boundaries."""

    root = Path(session_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Session directory not found: {root}")

    return SessionBundle(
        root=root,
        meta=_load_json(root / "meta" / "session.json"),
        realtime_events=_load_jsonl(root / "realtime" / "events.jsonl"),
        realtime_narration=_load_jsonl(root / "realtime" / "narration.jsonl"),
        realtime_feedback=_load_jsonl(root / "realtime" / "feedback" / "feedback.jsonl"),
        raw_video_path=_find_first_file(root / "raw" / "video", suffixes=(".mp4", ".mov", ".avi")),
        raw_audio_path=_find_first_file(root / "raw" / "audio", suffixes=(".wav", ".mp3", ".m4a")),
    )


def _find_first_file(root: Path, *, suffixes: tuple[str, ...]) -> Path | None:
    if not root.exists():
        return None
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            return path
    return None


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                items.append(payload)
    return items
