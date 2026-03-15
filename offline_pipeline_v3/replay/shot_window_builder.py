"""Shot/clip window construction for retrieval and semantic stages."""

from __future__ import annotations


def build_windows(*, end_timestamp_ms: float, window_ms: float, stride_ms: float) -> list[dict]:
    windows: list[dict] = []
    start_ms = 0.0
    clip_index = 0
    while start_ms <= end_timestamp_ms:
        windows.append(
            {
                "clip_id": f"clip_{clip_index:04d}",
                "start_ms": round(start_ms, 3),
                "end_ms": round(min(end_timestamp_ms, start_ms + window_ms), 3),
            }
        )
        clip_index += 1
        start_ms += stride_ms
    return windows
