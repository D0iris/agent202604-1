"""Camera stream wrapper built on top of OpenCV."""

from __future__ import annotations

import platform

import cv2
import numpy as np

from embodied_data_demo.core.logger import get_logger


LOGGER = get_logger("embodied_data_demo.camera")


class CameraOpenError(RuntimeError):
    """Raised when the configured camera cannot be opened."""


class CameraStream:
    """Thin camera abstraction for frame capture and cleanup."""

    def __init__(self, camera_index: int, frame_width: int, frame_height: int) -> None:
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open camera and apply requested capture properties."""

        if self._capture is not None and self._capture.isOpened():
            return

        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.camera_index, backend)
        if not capture.isOpened() and backend != cv2.CAP_ANY:
            capture.release()
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_ANY)

        if not capture.isOpened():
            raise CameraOpenError(
                f"Unable to open camera index {self.camera_index}. "
                "Check whether the camera exists and whether macOS camera permission is granted."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self._capture = capture

        actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        LOGGER.info("camera opened: index=%s", self.camera_index)
        LOGGER.info("frame size: %sx%s", actual_width, actual_height)

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next frame from the camera."""

        if self._capture is None or not self._capture.isOpened():
            raise CameraOpenError("Camera stream is not open. Call open() before read().")

        return self._capture.read()

    def release(self) -> None:
        """Release camera handle if it was opened."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None
