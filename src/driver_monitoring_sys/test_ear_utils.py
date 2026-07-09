"""
Module  : test_ear_utils.py
Package : src.driver_monitoring_sys
Purpose : Unit test stub validating the EAR formula, averaging, and smoothing
          helpers against known landmark fixtures. This is only used for testing.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from pathlib import Path
import sys
import unittest

if __package__ is None:  # allows `python test_ear_utils.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.driver_monitoring_sys.ear_utils import EarSmoother, average_ear, eye_aspect_ratio


class TestEyeAspectRatio(unittest.TestCase):
    """Validates the 6-point EAR formula against hand-computed fixtures."""

    def test_open_eye_fixture(self) -> None:
        """A symmetric open-eye hexagon should yield the hand-computed EAR of 2/3."""
        open_eye = [(0.0, 0.0), (1.0, -1.0), (2.0, -1.0), (3.0, 0.0), (2.0, 1.0), (1.0, 1.0)]
        self.assertAlmostEqual(eye_aspect_ratio(open_eye), 2.0 / 3.0, places=6)

    def test_closed_eye_fixture(self) -> None:
        """A fully flattened (zero vertical distance) fixture should yield EAR of 0."""
        closed_eye = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)]
        self.assertEqual(eye_aspect_ratio(closed_eye), 0.0)


class TestAverageEar(unittest.TestCase):
    """Validates the left/right EAR averaging helper."""

    def test_average_of_two_values(self) -> None:
        """average_ear should be the arithmetic mean of the two eyes' EAR."""
        self.assertAlmostEqual(average_ear(0.3, 0.2), 0.25, places=6)


class TestEarSmoother(unittest.TestCase):
    """Validates the moving-average smoothing helper."""

    def test_moving_average_over_window(self) -> None:
        """Smoother should average only the most recent `window_size` values."""
        smoother = EarSmoother(window_size=3)
        self.assertAlmostEqual(smoother.add(0.30), 0.30, places=6)
        self.assertAlmostEqual(smoother.add(0.20), 0.25, places=6)
        self.assertAlmostEqual(smoother.add(0.10), 0.20, places=6)
        # A fourth value pushes the first (0.30) out of the 3-item window.
        self.assertAlmostEqual(smoother.add(0.30), 0.20, places=6)


def main() -> None:
    """Run the EAR utility unit tests."""
    unittest.main()


if __name__ == "__main__":
    main()
