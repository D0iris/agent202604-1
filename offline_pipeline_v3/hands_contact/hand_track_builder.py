"""Build simple hand tracks and keypoint records."""

from __future__ import annotations

from offline_pipeline_v3.schemas.track_schema import HandTrackRecord


def build_hand_records(
    *,
    session_id: str,
    pipeline_version: str,
    frame_idx: int,
    timestamp_ms: float,
    hand_poses,
) -> tuple[list[dict], list[dict]]:
    tracks: list[dict] = []
    keypoints: list[dict] = []
    for index, hand in enumerate(hand_poses):
        side = str(hand.metadata.get("handedness", "unknown"))
        hand_id = hand.hand_id or f"hand_{frame_idx}_{index}"
        record = HandTrackRecord(
            session_id=session_id,
            pipeline_version=pipeline_version,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            hand_id=hand_id,
            side=side,
            bbox=list(hand.bbox_xyxy),
            confidence=float(hand.confidence),
            keypoints_xy=[list(point) for point in hand.keypoints_xy],
            metadata={"source": hand.metadata.get("source", "detector")},
        ).to_record()
        tracks.append(record)
        keypoints.append(
            {
                "session_id": session_id,
                "pipeline_version": pipeline_version,
                "frame_idx": frame_idx,
                "timestamp_ms": round(timestamp_ms, 3),
                "hand_id": hand_id,
                "side": side,
                "keypoints_xy": [list(point) for point in hand.keypoints_xy],
            }
        )
    return tracks, keypoints
