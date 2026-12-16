import argparse
import sys

import cv2

from src.camera import CameraError, WebcamStream
from src.config import CameraConfig, DisplayConfig, TrackerConfig
from src.fps_monitor import FPSMonitor
from src.hand_tracker import HandTracker
from src.visualizer import Visualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 1: Real-time 21-landmark webcam hand tracking."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Capture height (default: 480)")
    parser.add_argument("--hands", type=int, default=2, help="Max hands to track (default: 2)")
    parser.add_argument("--ids", action="store_true", help="Show 0-20 landmark indices on startup")
    return parser.parse_args()


def run() -> int:
    args = parse_args()

    cam_cfg = CameraConfig(index=args.camera, width=args.width, height=args.height)
    tracker_cfg = TrackerConfig(num_hands=args.hands)
    display_cfg = DisplayConfig(show_landmark_ids=args.ids)

    fps_monitor = FPSMonitor(window_size=30)
    visualizer = Visualizer(show_landmark_ids=display_cfg.show_landmark_ids)

    try:
        with WebcamStream(cam_cfg) as stream, HandTracker(tracker_cfg) as tracker:
            cv2.namedWindow(display_cfg.window_name, cv2.WINDOW_NORMAL)

            while True:
                frame = stream.read()
                if frame is None:
                    continue

                hands = tracker.process(frame)
                fps = fps_monitor.tick()
                visualizer.draw(frame, hands, fps)

                cv2.imshow(display_cfg.window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    break
                if key in (ord("l"), ord("L")):
                    visualizer.show_landmark_ids = not visualizer.show_landmark_ids

                # Exit cleanly if the user closes the window via the X button
                if cv2.getWindowProperty(display_cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

    except CameraError as exc:
        print(f"[CAMERA ERROR] {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"[RUNTIME ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())