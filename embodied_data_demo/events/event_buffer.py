"""Finite event-history buffer for recent track and pair context."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from embodied_data_demo.tracking.track_types import TrackedObject


@dataclass(frozen=True)
class TrackSnapshot:
    """Lightweight snapshot of a tracked object for event reasoning."""

    track_id: int
    class_name: str
    confidence: float
    frame_id: int
    timestamp_ms: float
    bbox_xyxy: list[float]
    center_xy: tuple[float, float]
    object_state: dict[str, object]


@dataclass(frozen=True)
class FrameContext:
    """All visible tracks for a single frame."""

    frame_id: int
    timestamp_ms: float
    tracks: dict[int, TrackSnapshot]


class EventBuffer:
    """Bounded in-memory history for event parser rules."""

    def __init__(self, history_size: int) -> None:
        if history_size < 1:
            raise ValueError("EventBuffer history_size must be >= 1.")
        self.history_size = history_size
        self._frames: deque[FrameContext] = deque(maxlen=history_size)

    def update(
        self,
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> None:
        """Append the latest frame context to the bounded history."""

        tracks: dict[int, TrackSnapshot] = {}
        for tracked_object in tracked_objects:
            if tracked_object.track_id < 0:
                continue
            center_xy = self._center_xy(tracked_object.bbox_xyxy)
            tracks[tracked_object.track_id] = TrackSnapshot(
                track_id=tracked_object.track_id,
                class_name=tracked_object.class_name,
                confidence=tracked_object.confidence,
                frame_id=tracked_object.frame_id,
                timestamp_ms=tracked_object.timestamp_ms,
                bbox_xyxy=[float(value) for value in tracked_object.bbox_xyxy],
                center_xy=center_xy,
                object_state=dict(tracked_object.object_state),
            )

        self._frames.append(
            FrameContext(
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
            )
        )

    def get_track_positions(
        self,
        track_id: int,
        num_frames: int | None = None,
    ) -> list[tuple[int, tuple[float, float], list[float]]]:
        """Return recent frame positions and bbox values for a track."""

        snapshots = self._track_snapshots(track_id, num_frames)
        return [(snapshot.frame_id, snapshot.center_xy, snapshot.bbox_xyxy) for snapshot in snapshots]

    def get_track_states(
        self,
        track_id: int,
        num_frames: int | None = None,
    ) -> list[dict[str, object]]:
        """Return recent object_state dictionaries for a track."""

        snapshots = self._track_snapshots(track_id, num_frames)
        return [snapshot.object_state for snapshot in snapshots]

    def get_pair_distances(
        self,
        track_id_a: int,
        track_id_b: int,
        num_frames: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return recent shared-frame center distances for a track pair."""

        distances: list[tuple[int, float]] = []
        for frame in self._recent_frames(num_frames):
            if track_id_a not in frame.tracks or track_id_b not in frame.tracks:
                continue
            center_a = frame.tracks[track_id_a].center_xy
            center_b = frame.tracks[track_id_b].center_xy
            distance = ((center_a[0] - center_b[0]) ** 2 + (center_a[1] - center_b[1]) ** 2) ** 0.5
            distances.append((frame.frame_id, distance))
        return distances

    def latest_snapshot(self, track_id: int) -> TrackSnapshot | None:
        """Return the most recent snapshot for a track."""

        snapshots = self._track_snapshots(track_id, num_frames=1)
        return snapshots[-1] if snapshots else None

    def reset(self) -> None:
        """Clear all buffered history."""

        self._frames.clear()

    def _track_snapshots(
        self,
        track_id: int,
        num_frames: int | None = None,
    ) -> list[TrackSnapshot]:
        snapshots: list[TrackSnapshot] = []
        for frame in self._recent_frames(num_frames):
            snapshot = frame.tracks.get(track_id)
            if snapshot is not None:
                snapshots.append(snapshot)
        return snapshots

    def _recent_frames(self, num_frames: int | None = None) -> list[FrameContext]:
        frames = list(self._frames)
        if num_frames is None:
            return frames
        return frames[-num_frames:]

    @staticmethod
    def _center_xy(bbox_xyxy: list[float]) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)
