from collections import deque
import time


class FPSMonitor:
    """Computes a smoothed rolling-average FPS."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))

    def tick(self) -> float:
        now = time.perf_counter()
        self._timestamps.append(now)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed