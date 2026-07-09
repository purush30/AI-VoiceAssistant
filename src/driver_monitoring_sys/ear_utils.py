"""
Module  : ear_utils.py
Package : src.driver_monitoring_sys
Purpose : Eye Aspect Ratio (EAR) math: landmark indexing, the EAR formula, and
          temporal smoothing to reduce landmark-jitter noise.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from collections import deque
import math
from typing import Protocol, Sequence

# MediaPipe Face Mesh landmark indices for the classic 6-point EAR scheme:
# p1/p4 are the eye corners, p2/p3 the upper-lid points, p6/p5 the lower-lid points.
LEFT_EYE_INDICES: tuple[int, int, int, int, int, int] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_INDICES: tuple[int, int, int, int, int, int] = (33, 160, 158, 133, 153, 144)


class NormalizedLandmark(Protocol):
    """Structural type for a single MediaPipe landmark (x, y normalized to [0, 1])."""

    x: float
    y: float


def landmarks_to_pixel_coords(
    landmarks: Sequence[NormalizedLandmark],
    indices: Sequence[int],
    frame_width: int,
    frame_height: int,
) -> list[tuple[float, float]]:
    """Convert normalized MediaPipe landmarks at `indices` to (x, y) pixel coordinates."""
    points = []
    for idx in indices:
        landmark = landmarks[idx]
        points.append((landmark.x * frame_width, landmark.y * frame_height))
    return points


def eye_aspect_ratio(eye_points: Sequence[tuple[float, float]]) -> float:
    """Compute the EAR for one eye from its 6 (p1..p6) pixel-coordinate points."""
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical = _euclidean_distance(p2, p6) + _euclidean_distance(p3, p5)
    horizontal = _euclidean_distance(p1, p4)
    return vertical / (2.0 * horizontal)


def average_ear(ear_left: float, ear_right: float) -> float:
    """Average the two per-eye EAR values into a single frame_ear."""
    return (ear_left + ear_right) / 2.0


def _euclidean_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


class EarSmoother:
    """Moving-average smoother over the last `window_size` frame_ear values."""

    def __init__(self, window_size: int = 3) -> None:
        self._history: deque[float] = deque(maxlen=window_size)

    def add(self, value: float) -> float:
        """Push a new EAR value and return the smoothed (moving-average) result."""
        self._history.append(value)
        return sum(self._history) / len(self._history)
