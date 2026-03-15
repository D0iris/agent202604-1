"""Shared session directory management for runtime_v2."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from shared.timing import SessionClock, utc_now_iso


SESSION_PATTERN = re.compile(r"(.+?)_(\d+)$")


@dataclass(frozen=True)
class SessionPaths:
    """Filesystem layout for one runtime_v2 session."""

    session_dir: Path
    raw_video_dir: Path
    raw_audio_dir: Path
    realtime_dir: Path
    meta_dir: Path
    offline_dir: Path
    video_path: Path
    audio_path: Path
    observation_log_path: Path
    event_log_path: Path
    narration_log_path: Path
    feedback_log_path: Path
    health_log_path: Path
    session_manifest_path: Path
    session_json_path: Path


class SessionStore:
    """Create and finalize one runtime_v2 session directory."""

    def __init__(self, dataset_root: str | Path, session_prefix: str, source_id: str) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.session_prefix = session_prefix
        self.source_id = source_id
        self.clock = SessionClock.start()
        self._start_perf_counter = perf_counter()
        self._finalized = False
        self._session_manifest: dict[str, Any] | None = None

        self.dataset_root.mkdir(parents=True, exist_ok=True)
        sessions_root = self.dataset_root / "sessions"
        sessions_root.mkdir(parents=True, exist_ok=True)

        session_id = self._allocate_session_id(sessions_root, session_prefix)
        session_dir = sessions_root / session_id
        raw_video_dir = session_dir / "raw" / "video"
        raw_audio_dir = session_dir / "raw" / "audio"
        realtime_dir = session_dir / "realtime"
        meta_dir = session_dir / "meta"
        offline_dir = session_dir / "offline"

        for path in (raw_video_dir, raw_audio_dir, realtime_dir, meta_dir, offline_dir):
            path.mkdir(parents=True, exist_ok=False)

        self.session_id = session_id
        self.paths = SessionPaths(
            session_dir=session_dir,
            raw_video_dir=raw_video_dir,
            raw_audio_dir=raw_audio_dir,
            realtime_dir=realtime_dir,
            meta_dir=meta_dir,
            offline_dir=offline_dir,
            video_path=raw_video_dir / f"{source_id}.mp4",
            audio_path=raw_audio_dir / f"{source_id}.wav",
            observation_log_path=realtime_dir / "observations.jsonl",
            event_log_path=realtime_dir / "events.jsonl",
            narration_log_path=realtime_dir / "narration.jsonl",
            feedback_log_path=realtime_dir / "feedback.jsonl",
            health_log_path=realtime_dir / "health.jsonl",
            session_manifest_path=realtime_dir / "session_manifest.json",
            session_json_path=meta_dir / "session.json",
        )

    def write_runtime_manifest(
        self,
        *,
        task_id: str,
        config_snapshot: dict[str, Any],
        model_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write the realtime session manifest at session start."""

        payload = {
            "session_id": self.session_id,
            "task_id": task_id,
            "video_path": str(self.paths.video_path),
            "audio_path": str(self.paths.audio_path),
            "start_ts_ms": round(self.clock.now_ms(), 3),
            "start_time": self.clock.start_wall_time_iso,
            "config_snapshot": config_snapshot,
            "model_settings": dict(model_settings or {}),
        }
        with self.paths.session_manifest_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        self._session_manifest = payload
        return payload

    def finalize(self, *, status: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Write final session metadata and update the realtime manifest."""

        if self._finalized:
            return {}
        end_ts_ms = round(self.clock.now_ms(), 3)
        record = {
            "session_id": self.session_id,
            "status": status,
            "source_id": self.source_id,
            "start_time": self.clock.start_wall_time_iso,
            "end_time": utc_now_iso(),
            "duration_sec": round(max(0.0, perf_counter() - self._start_perf_counter), 3),
            "raw_data_dir": str(self.paths.session_dir / "raw"),
            "realtime_dir": str(self.paths.realtime_dir),
            "offline_dir": str(self.paths.offline_dir),
            "extra": dict(extra or {}),
        }
        with self.paths.session_json_path.open("w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2)

        if self._session_manifest is not None:
            manifest = {
                **self._session_manifest,
                "end_ts_ms": end_ts_ms,
                "end_time": record["end_time"],
                "status": status,
            }
            with self.paths.session_manifest_path.open("w", encoding="utf-8") as file:
                json.dump(manifest, file, ensure_ascii=False, indent=2)

        self._finalized = True
        return record

    @staticmethod
    def _allocate_session_id(sessions_root: Path, prefix: str) -> str:
        max_index = 0
        for item in sessions_root.iterdir():
            if not item.is_dir():
                continue
            match = SESSION_PATTERN.match(item.name)
            if match is None:
                continue
            item_prefix, raw_index = match.groups()
            if item_prefix != prefix:
                continue
            max_index = max(max_index, int(raw_index))
        return f"{prefix}_{max_index + 1:04d}"
