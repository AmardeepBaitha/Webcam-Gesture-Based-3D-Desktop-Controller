import sys
from typing import Optional

import cv2
import numpy as np

from src.config import CameraConfig


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or stops delivering frames."""


class WebcamStream:
    """Managed webcam capture stream with basic fault tolerance."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures = 0

    def open(self) -> "WebcamStream":
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.config.index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.config.index)
        else:
            cap = cv2.VideoCapture(self.config.index)

        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open webcam at index {self.config.index}. "
                "Verify camera permissions and close apps using the camera."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._consecutive_failures = 0
        return self

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            raise CameraError("Attempted to read from an unopened webcam stream.")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.config.max_consecutive_failures:
                raise CameraError(
                    f"Webcam failed to return a frame "
                    f"{self._consecutive_failures} times in a row."
                )
            return None

        self._consecutive_failures = 0
        if self.config.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "WebcamStream":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()