"""Track postprocessing for v3 target-centric tracks."""

from __future__ import annotations


def postprocess_tracks(
    tracks: list[dict],
    *,
    min_track_length: int,
    reconnect_gap_ms: float = 1000.0,
) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for item in tracks:
        grouped.setdefault(str(item.get("track_id")), []).append(item)
    results: list[dict] = []
    for track_id, items in grouped.items():
        if len(items) < min_track_length:
            continue
        items.sort(key=lambda record: float(record.get("timestamp_ms", 0.0)))
        reconnect_count = 0
        previous_ts = None
        for record in items:
            current_ts = float(record.get("timestamp_ms", 0.0))
            if previous_ts is not None and current_ts - previous_ts > reconnect_gap_ms:
                reconnect_count += 1
            record["metadata"] = {
                **dict(record.get("metadata", {})),
                "postprocess_track_length": len(items),
                "alias_merge": "task_target_priority",
                "reconnect_count": reconnect_count,
            }
            results.append(record)
            previous_ts = current_ts
    return results
