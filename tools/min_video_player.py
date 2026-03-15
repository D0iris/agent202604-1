"""Minimal local video player for isolated OpenCV window testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


WINDOW_NAME = "Minimal Video Player"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Play one local video with plain OpenCV only.")
    parser.add_argument("video", help="Path to a local video file, for example video.mp4")
    return parser.parse_args()


def main() -> None:
    """Open a video file and play it frame by frame."""

    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"Video file does not exist: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    delay_ms = max(1, int(round(1000.0 / fps))) if fps and fps > 0 else 33

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(delay_ms) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
