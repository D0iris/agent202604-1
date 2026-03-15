"""Export an annotated offline_pipeline_v3 review video at source frame rate."""

from __future__ import annotations

import argparse
import bisect
import json
import shutil
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from offline_pipeline.session_loader import load_session_bundle
from offline_pipeline_v3.io.artifact_paths import build_artifact_paths
from shared.writers import OpenCVVideoWriter


FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
)

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an annotated offline_pipeline_v3 video.")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def export_annotated_video(session_dir: str | Path, *, output_path: str | Path | None = None) -> Path:
    bundle = load_session_bundle(session_dir)
    artifact_paths = build_artifact_paths(bundle.root)
    if bundle.raw_video_path is None:
        raise FileNotFoundError(f"No raw video found for session: {bundle.root}")

    target_tracks = _load_jsonl(artifact_paths.target_tracks)
    hand_tracks = _load_jsonl(artifact_paths.hand_tracks)
    hand_keypoints = _load_jsonl(artifact_paths.hand_keypoints)
    hand_contacts = _load_jsonl(artifact_paths.hand_target_contact)
    action_segments = _load_jsonl(artifact_paths.action_segments)
    acceptance_report = _load_json(artifact_paths.acceptance_report)
    quality_score = _load_json(artifact_paths.quality_score)
    manifest = _load_json(artifact_paths.manifest)

    capture = cv2.VideoCapture(str(bundle.raw_video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open source video: {bundle.raw_video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 30.0
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if frame_width <= 0 or frame_height <= 0:
        raise RuntimeError(f"Invalid source frame size: {bundle.raw_video_path}")

    final_output = Path(output_path).expanduser().resolve() if output_path is not None else artifact_paths.annotated_video
    final_output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = final_output.with_name(final_output.stem + ".video_only" + final_output.suffix)
    writer = OpenCVVideoWriter(temp_output, fps=fps, frame_size=(frame_width, frame_height))

    target_index = _build_latest_index(target_tracks, key_field="track_id")
    hand_track_index = _build_latest_index(hand_tracks, key_field="hand_id")
    hand_keypoint_index = _build_latest_index(hand_keypoints, key_field="hand_id")
    contact_index = _build_latest_index(hand_contacts, key_field="frame_idx", unique=False)
    narration_records = _normalize_narration(bundle.realtime_narration)

    frame_id = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                break
            frame_id += 1
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0.0:
                timestamp_ms = frame_id * (1000.0 / max(fps, 0.1))
            target_state = target_index.lookup(timestamp_ms=timestamp_ms)
            hand_track_state = hand_track_index.lookup(timestamp_ms=timestamp_ms)
            hand_keypoint_state = hand_keypoint_index.lookup(timestamp_ms=timestamp_ms)
            contact_state = contact_index.lookup(timestamp_ms=timestamp_ms)
            active_actions = [
                item
                for item in action_segments
                if float(item.get("start_ms", 0.0)) <= timestamp_ms <= float(item.get("end_ms", 0.0))
            ]
            current_narration = _latest_narration(narration_records, timestamp_ms=timestamp_ms)
            canvas = frame_bgr.copy()
            _draw_target_tracks(canvas, target_state)
            _draw_hands(canvas, hand_track_state, hand_keypoint_state, contact_state)
            _draw_header(
                canvas,
                session_id=bundle.session_id,
                task_id=str(manifest.get("task_id", "")),
                timestamp_ms=timestamp_ms,
                acceptance=str(acceptance_report.get("acceptance", "-")),
                focus_ratio=float(quality_score.get("target_lock_ratio", quality_score.get("task_target_lock_ratio", 0.0))),
            )
            _draw_side_panel(
                canvas,
                active_actions=active_actions,
                current_narration=current_narration,
                hand_mode=_resolve_hand_mode(hand_keypoint_state, hand_track_state),
            )
            writer.write_frame(canvas)
    finally:
        capture.release()
        writer.close()

    muxed = _mux_audio(video_only_path=temp_output, output_path=final_output, audio_path=bundle.raw_audio_path)
    if not muxed:
        temp_output.replace(final_output)
    return final_output


class _LatestIndex:
    def __init__(self, records: list[dict[str, Any]], *, key_field: str, unique: bool) -> None:
        self._by_ts: dict[float, dict[str, dict[str, Any]] | list[dict[str, Any]]] = {}
        grouped: dict[float, dict[str, dict[str, Any]] | list[dict[str, Any]]] = {}
        if unique:
            for record in records:
                timestamp_ms = round(float(record.get("timestamp_ms", 0.0)), 3)
                grouped.setdefault(timestamp_ms, {})
                per_frame = grouped[timestamp_ms]
                assert isinstance(per_frame, dict)
                per_frame[str(record.get(key_field, ""))] = record
        else:
            list_grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
            for record in records:
                timestamp_ms = round(float(record.get("timestamp_ms", 0.0)), 3)
                list_grouped[timestamp_ms].append(record)
            grouped = dict(list_grouped)
        self._by_ts = grouped
        self._seen_ts = sorted(grouped.keys())
        self._unique = unique
        gaps = [
            right - left
            for left, right in zip(self._seen_ts, self._seen_ts[1:])
            if right > left
        ]
        median_gap = gaps[len(gaps) // 2] if gaps else 0.0
        self._tolerance_ms = max(120.0, median_gap * 1.6) if median_gap > 0 else 180.0

    def lookup(self, *, timestamp_ms: float) -> list[dict[str, Any]]:
        if not self._seen_ts:
            return []
        position = bisect.bisect_left(self._seen_ts, timestamp_ms)
        candidates: list[float] = []
        if position < len(self._seen_ts):
            candidates.append(self._seen_ts[position])
        if position > 0:
            candidates.append(self._seen_ts[position - 1])
        nearest_ts = min(candidates, key=lambda item: abs(item - timestamp_ms))
        if abs(nearest_ts - timestamp_ms) > self._tolerance_ms:
            return []
        payload = self._by_ts.get(nearest_ts)
        if payload is None:
            return []
        if self._unique:
            assert isinstance(payload, dict)
            return list(payload.values())
        assert isinstance(payload, list)
        return list(payload)


def _build_latest_index(records: list[dict[str, Any]], *, key_field: str, unique: bool = True) -> _LatestIndex:
    return _LatestIndex(records, key_field=key_field, unique=unique)


def _draw_target_tracks(canvas: np.ndarray, tracks: list[dict[str, Any]]) -> None:
    for item in tracks:
        bbox = [int(round(value)) for value in item.get("bbox", [0, 0, 0, 0])]
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        color = (48, 210, 255) if bool(item.get("is_task_target", False)) else (120, 180, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{item.get('label', 'target')} {item.get('track_id', '')} {float(item.get('track_confidence', 0.0)):.2f}"
        cv2.rectangle(canvas, (x1, max(0, y1 - 24)), (min(canvas.shape[1] - 1, x1 + 260), y1), color, -1)
        cv2.putText(canvas, label, (x1 + 6, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 16, 16), 1, cv2.LINE_AA)


def _draw_hands(
    canvas: np.ndarray,
    hand_tracks: list[dict[str, Any]],
    hand_keypoints: list[dict[str, Any]],
    hand_contacts: list[dict[str, Any]],
) -> None:
    bbox_by_hand = {str(item.get("hand_id", "")): item for item in hand_tracks}
    contact_lookup: dict[str, str] = {}
    for record in hand_contacts:
        for contact in list(record.get("contacts", []) or []):
            hand_id = str(contact.get("hand_id", ""))
            relation = str(contact.get("relation", ""))
            contact_lookup[hand_id] = relation

    drawn_ids: set[str] = set()
    for item in hand_keypoints:
        hand_id = str(item.get("hand_id", ""))
        points = [list(point) for point in list(item.get("keypoints_xy", []) or [])]
        track = bbox_by_hand.get(hand_id, {})
        color = _color_for_hand(hand_id)
        if points:
            for start_index, end_index in HAND_EDGES:
                if start_index >= len(points) or end_index >= len(points):
                    continue
                start = points[start_index]
                end = points[end_index]
                cv2.line(canvas, _pt(start), _pt(end), color, 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(canvas, _pt(point), 3, color, -1, cv2.LINE_AA)
        _draw_hand_box(canvas, track=track, hand_id=hand_id, relation=contact_lookup.get(hand_id), color=color)
        drawn_ids.add(hand_id)
    for item in hand_tracks:
        hand_id = str(item.get("hand_id", ""))
        if hand_id in drawn_ids:
            continue
        _draw_hand_box(
            canvas,
            track=item,
            hand_id=hand_id,
            relation=contact_lookup.get(hand_id),
            color=_color_for_hand(hand_id),
        )


def _draw_hand_box(
    canvas: np.ndarray,
    *,
    track: dict[str, Any],
    hand_id: str,
    relation: str | None,
    color: tuple[int, int, int],
) -> None:
    bbox = [int(round(value)) for value in list(track.get("bbox", []))[:4]]
    if len(bbox) != 4:
        return
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
    side = str(track.get("side", "unknown"))
    side_label = "left" if side == "left" else "right" if side == "right" else "hand"
    label = side_label if relation in (None, "") else f"{side_label} {relation}"
    cv2.putText(canvas, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def _draw_header(
    canvas: np.ndarray,
    *,
    session_id: str,
    task_id: str,
    timestamp_ms: float,
    acceptance: str,
    focus_ratio: float,
) -> None:
    _panel(canvas, x=16, y=16, w=430, h=94)
    text = _TextCanvas(canvas)
    text.text((30, 28), f"session: {session_id}", 22, (236, 236, 236))
    text.text((30, 56), f"task: {task_id or '-'}", 20, (195, 220, 245))
    text.text((30, 82), f"time: {timestamp_ms:.1f} ms  acceptance: {acceptance}  lock: {focus_ratio:.2f}", 18, (195, 220, 245))
    canvas[:] = text.to_bgr()


def _draw_side_panel(
    canvas: np.ndarray,
    *,
    active_actions: list[dict[str, Any]],
    current_narration: dict[str, Any] | None,
    hand_mode: str,
) -> None:
    h, w = canvas.shape[:2]
    _panel(canvas, x=w - 380, y=16, w=364, h=210)
    text = _TextCanvas(canvas)
    text.text((w - 362, 28), "offline v3 overlay", 24, (236, 236, 236))
    text.text((w - 362, 60), f"hands: {hand_mode}", 18, (195, 220, 245))
    if active_actions:
        text.text((w - 362, 88), "actions:", 18, (195, 220, 245))
        top = 112
        for item in active_actions[:4]:
            line = f"- {item.get('action_type', 'unknown')} ({float(item.get('confidence', 0.0)):.2f})"
            text.text((w - 352, top), line, 18, (236, 236, 236))
            top += 24
    else:
        text.text((w - 362, 96), "actions: -", 18, (236, 236, 236))
    utterance = "-"
    if current_narration is not None:
        utterance = str(current_narration.get("text") or current_narration.get("raw_text") or "-")
    wrapped = textwrap_lines(f"narration: {utterance}", width=22, max_lines=3)
    top = h - 106
    _panel(canvas, x=16, y=h - 124, w=w - 32, h=108)
    text = _TextCanvas(canvas)
    for index, line in enumerate(wrapped):
        text.text((30, top + index * 26), line, 20, (236, 236, 236))
    canvas[:] = text.to_bgr()


def _resolve_hand_mode(hand_keypoints: list[dict[str, Any]], hand_tracks: list[dict[str, Any]]) -> str:
    if any(list(item.get("keypoints_xy", []) or []) for item in hand_keypoints):
        return "joint_keypoints"
    if hand_tracks:
        return "bbox_only"
    return "unavailable"


def _latest_narration(records: list[dict[str, Any]], *, timestamp_ms: float) -> dict[str, Any] | None:
    latest = None
    for item in records:
        if float(item.get("end_ts_ms", item.get("timestamp_ms", 0.0))) <= timestamp_ms:
            latest = item
        else:
            break
    return latest


def _normalize_narration(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = sorted(
        [dict(item) for item in records],
        key=lambda item: float(item.get("end_ts_ms", item.get("timestamp_ms", 0.0))),
    )
    return normalized


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                items.append(payload)
    return items


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _mux_audio(*, video_only_path: Path, output_path: Path, audio_path: Path | None) -> bool:
    if audio_path is None or not audio_path.exists():
        return False
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(video_only_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        return False
    try:
        video_only_path.unlink()
    except FileNotFoundError:
        pass
    return True


def _color_for_hand(hand_id: str) -> tuple[int, int, int]:
    lowered = hand_id.lower()
    if "left" in lowered:
        return (90, 220, 90)
    if "right" in lowered:
        return (90, 170, 255)
    return (255, 210, 90)


def _pt(value: list[float]) -> tuple[int, int]:
    return int(round(value[0])), int(round(value[1]))


def _panel(frame: np.ndarray, *, x: int, y: int, w: int, h: int) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (14, 14, 18), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0.0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (65, 85, 110), 1)


def textwrap_lines(text: str, *, width: int, max_lines: int) -> list[str]:
    import textwrap

    lines = textwrap.wrap(text or "-", width=width) or ["-"]
    return lines[:max_lines]


class _TextCanvas:
    def __init__(self, frame_bgr: np.ndarray) -> None:
        self._image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._draw = ImageDraw.Draw(self._image)

    def text(self, position: tuple[int, int], value: str, size: int, color_bgr: tuple[int, int, int]) -> None:
        self._draw.text(position, value, font=_load_font(size), fill=_bgr_to_rgb(color_bgr))

    def to_bgr(self) -> np.ndarray:
        return cv2.cvtColor(np.asarray(self._image), cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = color
    return red, green, blue


def main() -> int:
    args = parse_args()
    export_annotated_video(args.session, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
