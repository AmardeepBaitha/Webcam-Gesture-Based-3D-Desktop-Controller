from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Tuple
import urllib.error
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from src.config import TrackerConfig

# Standard 21-landmark hand skeleton edges
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)

FINGERTIP_INDICES = frozenset({4, 8, 12, 16, 20})


@dataclass(frozen=True)
class TrackedHand:
    """Normalized (0..1) and pixel coordinates for all 21 hand landmarks."""

    landmarks_norm: List[Tuple[float, float, float]]
    landmarks_px: List[Tuple[int, int]]
    handedness: str
    score: float


def ensure_model_downloaded(model_path: Path, model_url: str) -> Path:
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(".task.tmp")
    print(f"[INFO] Downloading MediaPipe hand landmarker model to {model_path}...")

    try:
        urllib.request.urlretrieve(model_url, temp_path)
        temp_path.replace(model_path)
    except (urllib.error.URLError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download model from {model_url}: {exc}\n"
            f"Download it manually and place it at: {model_path.resolve()}"
        ) from exc

    return model_path


class HandTracker:
    """Real-time 21-landmark hand tracker using MediaPipe Tasks (VIDEO mode)."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        model_path = ensure_model_downloaded(config.model_path, config.model_url)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_detection_confidence,
            min_hand_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()
        self._last_timestamp_ms = -1

    def _next_timestamp_ms(self) -> int:
        ts_ms = int((time.perf_counter() - self._start_time) * 1000)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms
        return ts_ms

    def process(self, bgr_frame: np.ndarray) -> List[TrackedHand]:
        height, width = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._detector.detect_for_video(mp_image, self._next_timestamp_ms())
        if not result.hand_landmarks:
            return []

        tracked_hands: List[TrackedHand] = []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            norm_coords = [(lm.x, lm.y, lm.z) for lm in hand_lms]
            px_coords = [
                (
                    min(max(int(lm.x * width), 0), width - 1),
                    min(max(int(lm.y * height), 0), height - 1),
                )
                for lm in hand_lms
            ]

            label = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                label = category.category_name
                score = float(category.score)

            tracked_hands.append(
                TrackedHand(
                    landmarks_norm=norm_coords,
                    landmarks_px=px_coords,
                    handedness=label,
                    score=score,
                )
            )

        return tracked_hands

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()