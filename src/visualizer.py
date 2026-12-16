from typing import Sequence

import cv2
import numpy as np

from src.hand_tracker import FINGERTIP_INDICES, HAND_CONNECTIONS, TrackedHand


class Visualizer:
    """Draws hand skeletons, landmark indices, and an FPS status bar."""

    def __init__(self, show_landmark_ids: bool = False) -> None:
        self.show_landmark_ids = show_landmark_ids

    def draw(
        self,
        frame: np.ndarray,
        hands: Sequence[TrackedHand],
        fps: float,
    ) -> np.ndarray:
        for hand in hands:
            self._draw_hand(frame, hand)
        self._draw_hud(frame, fps, len(hands))
        return frame

    def _draw_hand(self, frame: np.ndarray, hand: TrackedHand) -> None:
        pts = hand.landmarks_px

        # Draw bone connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                pts[start_idx],
                pts[end_idx],
                color=(220, 220, 220),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        # Draw 21 landmark joints (fingertips highlighted in cyan)
        for idx, (x, y) in enumerate(pts):
            if idx in FINGERTIP_INDICES:
                color, radius = (255, 220, 0), 6
            else:
                color, radius = (0, 200, 100), 4

            cv2.circle(frame, (x, y), radius, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (x, y), radius, (20, 20, 20), 1, lineType=cv2.LINE_AA)

            if self.show_landmark_ids:
                cv2.putText(
                    frame,
                    str(idx),
                    (x + 6, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Label handedness near the wrist (landmark 0)
        wrist_x, wrist_y = pts[0]
        label = f"{hand.handedness} ({hand.score:.0%})"
        cv2.putText(
            frame,
            label,
            (max(wrist_x - 35, 8), min(wrist_y + 24, frame.shape[0] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )

    def _draw_hud(self, frame: np.ndarray, fps: float, hand_count: int) -> None:
        height, width = frame.shape[:2]
        bar_height = 36

        # Semi-transparent top status bar
        overlay = frame[:bar_height, :width].copy()
        cv2.rectangle(overlay, (0, 0), (width, bar_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame[:bar_height, :width], 0.35, 0, frame[:bar_height, :width])

        if fps >= 25.0:
            fps_color = (80, 230, 80)
        elif fps >= 15.0:
            fps_color = (0, 215, 255)
        else:
            fps_color = (60, 80, 255)

        cv2.putText(
            frame,
            f"FPS: {fps:5.1f}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            fps_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Hands: {hand_count}",
            (145, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "[L] IDs  [Q/ESC] Quit",
            (max(width - 210, 250), 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )