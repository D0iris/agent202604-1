"""Load a completed session directory and build review-friendly indices."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LoadedSession:
    """In-memory representation of a completed session and its review indices."""

    session_dir: Path
    review_dir: Path
    session_record: dict[str, Any]
    video_path: Path
    frames: list[dict[str, Any]]
    tracks: list[dict[str, Any]]
    events: list[dict[str, Any]]
    utterances: list[dict[str, Any]]
    utterance_alignments: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    reasoning: list[dict[str, Any]]
    hand_tracks: list[dict[str, Any]]
    hand_keypoints: list[dict[str, Any]]
    hand_object_contacts: list[dict[str, Any]]
    frames_by_id: dict[int, dict[str, Any]]
    tracks_by_id: dict[int, dict[str, Any]]
    events_by_id: dict[str, dict[str, Any]]
    events_by_type: dict[str, list[dict[str, Any]]]
    utterances_by_id: dict[str, dict[str, Any]]
    utterance_alignments_by_utterance_id: dict[str, dict[str, Any]]
    actions_by_id: dict[str, dict[str, Any]]
    reasoning_by_id: dict[str, dict[str, Any]]
    reasoning_by_utterance_id: dict[str, dict[str, Any]]
    ordered_frame_ids: list[int]
    ordered_frame_timestamps_ms: list[float]
    frame_id_to_index: dict[int, int]
    track_id_to_frame_ids: dict[int, list[int]]
    active_events_by_frame_id: dict[int, list[dict[str, Any]]]
    active_actions_by_frame_id: dict[int, list[dict[str, Any]]]
    active_utterances_by_frame_id: dict[int, list[dict[str, Any]]]
    active_reasoning_by_frame_id: dict[int, list[dict[str, Any]]]
    hand_tracks_by_frame_id: dict[int, list[dict[str, Any]]]
    hand_keypoints_by_frame_id: dict[int, list[dict[str, Any]]]
    hand_contacts_by_frame_id: dict[int, list[dict[str, Any]]]
    ordered_utterance_ids: list[str]
    ordered_reasoning_ids: list[str]

    @property
    def total_frames(self) -> int:
        return len(self.frames)

    @property
    def total_tracks(self) -> int:
        return len(self.tracks)

    @property
    def total_events(self) -> int:
        return len(self.events)


class SessionLoader:
    """Load a session directory and expose lookup helpers for review tooling."""

    def __init__(self, session_dir: str | Path) -> None:
        self.session_dir = Path(session_dir).expanduser().resolve()

    def load(self) -> LoadedSession:
        """Load all required session artifacts and precompute lookup indices."""

        if not self.session_dir.exists():
            raise FileNotFoundError(f"Session directory does not exist: {self.session_dir}")
        if not self.session_dir.is_dir():
            raise NotADirectoryError(f"Session path is not a directory: {self.session_dir}")

        meta_path = self.session_dir / "meta" / "session.json"
        annotations_dir = self.session_dir / "annotations"
        frames_path = annotations_dir / "frames.jsonl"
        tracks_path = annotations_dir / "tracks.jsonl"
        events_path = annotations_dir / "events.jsonl"
        utterances_path = annotations_dir / "utterances.jsonl"
        utterance_alignments_path = annotations_dir / "utterance_alignment.jsonl"
        relations_path = annotations_dir / "relations.jsonl"
        actions_path = annotations_dir / "actions.jsonl"
        reasoning_path = annotations_dir / "reasoning.jsonl"
        hand_tracks_path = annotations_dir / "hand_tracks.jsonl"
        hand_keypoints_path = annotations_dir / "hand_keypoints.jsonl"
        hand_object_contacts_path = annotations_dir / "hand_object_contact.jsonl"

        session_record = self._load_json(meta_path)
        frames = self._load_jsonl(frames_path)
        tracks = self._load_jsonl(tracks_path)
        events = self._load_jsonl(events_path)
        utterances = self._load_optional_jsonl(utterances_path)
        utterance_alignments = self._load_optional_jsonl(utterance_alignments_path)
        relations = self._load_optional_jsonl(relations_path)
        actions = self._load_optional_jsonl(actions_path)
        reasoning = self._load_optional_jsonl(reasoning_path)
        hand_tracks = self._load_optional_jsonl(hand_tracks_path)
        hand_keypoints = self._load_optional_jsonl(hand_keypoints_path)
        hand_object_contacts = self._load_optional_jsonl(hand_object_contacts_path)
        video_path = self._resolve_video_path(session_record)
        review_dir = self.session_dir / "review"
        review_dir.mkdir(parents=True, exist_ok=True)

        frames_by_id = {int(frame["frame_id"]): frame for frame in frames}
        ordered_frame_ids = sorted(frames_by_id.keys())
        ordered_frame_timestamps_ms = [
            float(frames_by_id[frame_id].get("timestamp_ms", 0.0))
            for frame_id in ordered_frame_ids
        ]
        frame_id_to_index = {frame_id: index for index, frame_id in enumerate(ordered_frame_ids)}
        tracks_by_id = {int(track["track_id"]): track for track in tracks}
        events_by_id = {str(event["event_id"]): event for event in events}
        utterances_by_id = {
            str(utterance["utterance_id"]): utterance
            for utterance in utterances
            if "utterance_id" in utterance
        }
        utterance_alignments_by_utterance_id = {
            str(record["utterance_id"]): record
            for record in utterance_alignments
            if "utterance_id" in record
        }
        actions_by_id = {
            str(record["action_id"]): record
            for record in actions
            if "action_id" in record
        }
        reasoning_by_id = {
            str(record["reasoning_id"]): record
            for record in reasoning
            if "reasoning_id" in record
        }
        reasoning_by_utterance_id = {
            str(record["utterance_id"]): record
            for record in reasoning
            if "utterance_id" in record
        }
        events_by_type: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            events_by_type.setdefault(str(event["event_type"]), []).append(event)
        for event_list in events_by_type.values():
            event_list.sort(key=lambda event: (int(event["start_frame"]), str(event["event_id"])))

        track_id_to_frame_ids = self._build_track_frame_index(frames)
        active_events_by_frame_id = self._build_active_event_index(events, ordered_frame_ids)
        active_actions_by_frame_id = self._build_active_event_index(actions, ordered_frame_ids)
        active_utterances_by_frame_id = self._build_active_annotation_index(
            records=utterances,
            ordered_frame_ids=ordered_frame_ids,
            ordered_frame_timestamps_ms=ordered_frame_timestamps_ms,
            start_key="start_time_ms",
            end_key="end_time_ms",
            identity_key="utterance_id",
        )
        reasoning_time_ranges = self._build_reasoning_time_ranges(
            reasoning=reasoning,
            utterances_by_id=utterances_by_id,
            utterance_alignments_by_utterance_id=utterance_alignments_by_utterance_id,
            actions_by_id=actions_by_id,
        )
        active_reasoning_by_frame_id = self._build_active_annotation_index(
            records=reasoning,
            ordered_frame_ids=ordered_frame_ids,
            ordered_frame_timestamps_ms=ordered_frame_timestamps_ms,
            identity_key="reasoning_id",
            time_ranges=reasoning_time_ranges,
        )
        hand_tracks_by_frame_id = self._build_records_by_frame_id(hand_tracks)
        hand_keypoints_by_frame_id = self._build_records_by_frame_id(hand_keypoints)
        hand_contacts_by_frame_id = self._build_records_by_frame_id(hand_object_contacts)
        ordered_utterance_ids = [
            str(item["utterance_id"])
            for item in sorted(
                utterances,
                key=lambda item: (
                    float(item.get("start_time_ms", 0.0)),
                    str(item.get("utterance_id", "")),
                ),
            )
            if "utterance_id" in item
        ]
        ordered_reasoning_ids = [
            str(item["reasoning_id"])
            for item in sorted(
                reasoning,
                key=lambda item: (
                    reasoning_time_ranges.get(str(item.get("reasoning_id", "")), (0.0, 0.0))[0],
                    str(item.get("reasoning_id", "")),
                ),
            )
            if "reasoning_id" in item
        ]

        return LoadedSession(
            session_dir=self.session_dir,
            review_dir=review_dir,
            session_record=session_record,
            video_path=video_path,
            frames=frames,
            tracks=tracks,
            events=events,
            utterances=utterances,
            utterance_alignments=utterance_alignments,
            relations=relations,
            actions=actions,
            reasoning=reasoning,
            hand_tracks=hand_tracks,
            hand_keypoints=hand_keypoints,
            hand_object_contacts=hand_object_contacts,
            frames_by_id=frames_by_id,
            tracks_by_id=tracks_by_id,
            events_by_id=events_by_id,
            events_by_type=events_by_type,
            utterances_by_id=utterances_by_id,
            utterance_alignments_by_utterance_id=utterance_alignments_by_utterance_id,
            actions_by_id=actions_by_id,
            reasoning_by_id=reasoning_by_id,
            reasoning_by_utterance_id=reasoning_by_utterance_id,
            ordered_frame_ids=ordered_frame_ids,
            ordered_frame_timestamps_ms=ordered_frame_timestamps_ms,
            frame_id_to_index=frame_id_to_index,
            track_id_to_frame_ids=track_id_to_frame_ids,
            active_events_by_frame_id=active_events_by_frame_id,
            active_actions_by_frame_id=active_actions_by_frame_id,
            active_utterances_by_frame_id=active_utterances_by_frame_id,
            active_reasoning_by_frame_id=active_reasoning_by_frame_id,
            hand_tracks_by_frame_id=hand_tracks_by_frame_id,
            hand_keypoints_by_frame_id=hand_keypoints_by_frame_id,
            hand_contacts_by_frame_id=hand_contacts_by_frame_id,
            ordered_utterance_ids=ordered_utterance_ids,
            ordered_reasoning_ids=ordered_reasoning_ids,
        )

    @staticmethod
    def get_frame_record(session: LoadedSession, frame_id: int) -> dict[str, Any]:
        if frame_id not in session.frames_by_id:
            raise KeyError(f"Frame {frame_id} not found in session {session.session_dir}")
        return session.frames_by_id[frame_id]

    @staticmethod
    def get_event_by_id(session: LoadedSession, event_id: str) -> dict[str, Any]:
        if event_id not in session.events_by_id:
            raise KeyError(f"Event {event_id} not found in session {session.session_dir}")
        return session.events_by_id[event_id]

    @staticmethod
    def get_events_by_type(session: LoadedSession, event_type: str) -> list[dict[str, Any]]:
        return list(session.events_by_type.get(event_type, []))

    @staticmethod
    def get_utterance_by_id(session: LoadedSession, utterance_id: str) -> dict[str, Any]:
        if utterance_id not in session.utterances_by_id:
            raise KeyError(f"Utterance {utterance_id} not found in session {session.session_dir}")
        return session.utterances_by_id[utterance_id]

    @staticmethod
    def get_reasoning_by_id(session: LoadedSession, reasoning_id: str) -> dict[str, Any]:
        if reasoning_id not in session.reasoning_by_id:
            raise KeyError(f"Reasoning {reasoning_id} not found in session {session.session_dir}")
        return session.reasoning_by_id[reasoning_id]

    @staticmethod
    def get_track_record(session: LoadedSession, track_id: int) -> dict[str, Any]:
        if track_id not in session.tracks_by_id:
            raise KeyError(f"Track {track_id} not found in session {session.session_dir}")
        return session.tracks_by_id[track_id]

    @staticmethod
    def get_active_events(
        session: LoadedSession,
        frame_id: int,
        event_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        events = list(session.active_events_by_frame_id.get(frame_id, []))
        if event_type_filter is None:
            return events
        return [event for event in events if str(event.get("event_type")) == event_type_filter]

    @staticmethod
    def get_active_actions(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.active_actions_by_frame_id.get(frame_id, []))

    @staticmethod
    def get_active_utterances(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.active_utterances_by_frame_id.get(frame_id, []))

    @staticmethod
    def get_active_reasoning(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.active_reasoning_by_frame_id.get(frame_id, []))

    @staticmethod
    def get_hand_tracks(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.hand_tracks_by_frame_id.get(frame_id, []))

    @staticmethod
    def get_hand_keypoints(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.hand_keypoints_by_frame_id.get(frame_id, []))

    @staticmethod
    def get_hand_contacts(session: LoadedSession, frame_id: int) -> list[dict[str, Any]]:
        return list(session.hand_contacts_by_frame_id.get(frame_id, []))

    @staticmethod
    def nearest_frame_index(session: LoadedSession, frame_id: int) -> int:
        """Return the nearest playable frame index for a requested frame id."""

        if not session.ordered_frame_ids:
            raise ValueError("Session has no frames.")
        insert_index = bisect_left(session.ordered_frame_ids, frame_id)
        if insert_index <= 0:
            return 0
        if insert_index >= len(session.ordered_frame_ids):
            return len(session.ordered_frame_ids) - 1
        prev_frame = session.ordered_frame_ids[insert_index - 1]
        next_frame = session.ordered_frame_ids[insert_index]
        if abs(prev_frame - frame_id) <= abs(next_frame - frame_id):
            return insert_index - 1
        return insert_index

    @staticmethod
    def nearest_frame_index_for_timestamp(session: LoadedSession, timestamp_ms: float) -> int:
        """Return the nearest playable frame index for a requested timestamp."""

        if not session.ordered_frame_timestamps_ms:
            raise ValueError("Session has no frames.")
        insert_index = bisect_left(session.ordered_frame_timestamps_ms, timestamp_ms)
        if insert_index <= 0:
            return 0
        if insert_index >= len(session.ordered_frame_timestamps_ms):
            return len(session.ordered_frame_timestamps_ms) - 1
        prev_ts = session.ordered_frame_timestamps_ms[insert_index - 1]
        next_ts = session.ordered_frame_timestamps_ms[insert_index]
        if abs(prev_ts - timestamp_ms) <= abs(next_ts - timestamp_ms):
            return insert_index - 1
        return insert_index

    def _resolve_video_path(self, session_record: dict[str, Any]) -> Path:
        camera_id = str(session_record.get("camera_id", "cam_front"))
        preferred = self.session_dir / "raw" / "video" / f"{camera_id}.mp4"
        if preferred.exists():
            return preferred

        video_dir = self.session_dir / "raw" / "video"
        videos = sorted(video_dir.glob("*.mp4"))
        if not videos:
            raise FileNotFoundError(f"No MP4 video found under {video_dir}")
        return videos[0]

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Required JSON file is missing: {path}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse JSON file {path}: {exc}") from exc

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"Required JSONL file is missing: {path}")

        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Failed to parse JSONL file {path} at line {line_number}: {exc}") from exc
        return records

    @staticmethod
    def _load_optional_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return SessionLoader._load_jsonl(path)

    @staticmethod
    def _build_track_frame_index(frames: list[dict[str, Any]]) -> dict[int, list[int]]:
        track_index: dict[int, list[int]] = {}
        for frame in frames:
            frame_id = int(frame["frame_id"])
            for obj in frame.get("objects", []):
                track_id = int(obj.get("track_id", -1))
                if track_id < 0:
                    continue
                track_index.setdefault(track_id, []).append(frame_id)
        return track_index

    @staticmethod
    def _build_active_event_index(
        events: list[dict[str, Any]],
        ordered_frame_ids: list[int],
    ) -> dict[int, list[dict[str, Any]]]:
        active_events: dict[int, list[dict[str, Any]]] = {}
        for event in events:
            start_frame = int(event["start_frame"])
            end_frame = int(event["end_frame"])
            start_index = bisect_left(ordered_frame_ids, start_frame)
            end_index = bisect_right(ordered_frame_ids, end_frame)
            for frame_id in ordered_frame_ids[start_index:end_index]:
                active_events.setdefault(frame_id, []).append(event)

        for frame_events in active_events.values():
            frame_events.sort(
                key=lambda event: (
                    int(event["start_frame"]),
                    str(event.get("event_id", event.get("action_id", ""))),
                )
            )
        return active_events

    @staticmethod
    def _build_active_annotation_index(
        *,
        records: list[dict[str, Any]],
        ordered_frame_ids: list[int],
        ordered_frame_timestamps_ms: list[float],
        identity_key: str,
        start_key: str = "start_time_ms",
        end_key: str = "end_time_ms",
        time_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> dict[int, list[dict[str, Any]]]:
        active_records: dict[int, list[dict[str, Any]]] = {}
        if not ordered_frame_ids:
            return active_records

        for record in records:
            record_id = str(record.get(identity_key, ""))
            if not record_id:
                continue
            if time_ranges is not None:
                start_time_ms, end_time_ms = time_ranges.get(record_id, (None, None))
            else:
                start_time_ms = record.get(start_key)
                end_time_ms = record.get(end_key)
            if start_time_ms is None or end_time_ms is None:
                continue

            start_index = bisect_left(ordered_frame_timestamps_ms, float(start_time_ms))
            end_index = bisect_right(ordered_frame_timestamps_ms, float(end_time_ms))
            for frame_id in ordered_frame_ids[start_index:end_index]:
                active_records.setdefault(frame_id, []).append(record)

        for frame_records in active_records.values():
            frame_records.sort(
                key=lambda item: (
                    time_ranges.get(str(item.get(identity_key, "")), (0.0, 0.0))[0]
                    if time_ranges is not None
                    else float(item.get(start_key, 0.0)),
                    str(item.get(identity_key, "")),
                )
            )
        return active_records

    @staticmethod
    def _build_reasoning_time_ranges(
        *,
        reasoning: list[dict[str, Any]],
        utterances_by_id: dict[str, dict[str, Any]],
        utterance_alignments_by_utterance_id: dict[str, dict[str, Any]],
        actions_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, tuple[float, float]]:
        time_ranges: dict[str, tuple[float, float]] = {}
        for record in reasoning:
            reasoning_id = str(record.get("reasoning_id", ""))
            utterance_id = str(record.get("utterance_id", ""))
            if not reasoning_id or not utterance_id:
                continue

            alignment = utterance_alignments_by_utterance_id.get(utterance_id, {})
            utterance = utterances_by_id.get(utterance_id, {})
            linked_action_ids = list(alignment.get("linked_action_ids", []) or [])
            action_time_candidates: list[float] = []
            for action_id in linked_action_ids:
                action = actions_by_id.get(str(action_id), {})
                if not action:
                    continue
                action_time_candidates.extend(
                    [
                        float(action.get("start_time_ms", 0.0)),
                        float(action.get("end_time_ms", 0.0)),
                    ]
                )
            start_time_ms = alignment.get("start_time_ms", utterance.get("start_time_ms"))
            end_time_ms = alignment.get("end_time_ms", utterance.get("end_time_ms"))
            if start_time_ms is None or end_time_ms is None:
                continue
            if action_time_candidates:
                start_time_ms = min(float(start_time_ms), min(action_time_candidates))
                end_time_ms = max(float(end_time_ms), max(action_time_candidates))
            time_ranges[reasoning_id] = (float(start_time_ms), float(end_time_ms))
        return time_ranges

    @staticmethod
    def _build_records_by_frame_id(records: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        index: dict[int, list[dict[str, Any]]] = {}
        for record in records:
            frame_id = record.get("frame_id")
            if frame_id is None:
                continue
            index.setdefault(int(frame_id), []).append(record)
        return index
