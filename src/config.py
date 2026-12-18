from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    flip_horizontal: bool = True
    max_consecutive_failures: int = 15


@dataclass(frozen=True)
class TrackerConfig:
    model_path: Path = Path("models/hand_landmarker.task")
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class DisplayConfig:
    window_name: str = "Webcam Gesture 3D Controller - Week 1"
    show_landmark_ids: bool = False