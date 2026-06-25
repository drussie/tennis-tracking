from __future__ import annotations

import unittest

from modern_tennis_tracker.ball_tracking import (
    BallTrackConfig,
    build_ball_track,
    segment_ball_track,
)
from modern_tennis_tracker.models import Detection


def ball(frame_number: int, x: float, y: float, confidence: float = 0.9) -> Detection:
    return Detection(
        frame_number=frame_number,
        label="ball",
        confidence=confidence,
        xyxy=(x - 2, y - 2, x + 2, y + 2),
        class_name="ball",
    )


class BallTrackingTest(unittest.TestCase):
    def test_interpolates_short_gaps(self) -> None:
        detections = [
            ball(0, 10, 10),
            None,
            ball(2, 30, 30),
        ]

        points = build_ball_track(detections, fps=30.0, config=BallTrackConfig())

        self.assertEqual(points[1].status, "interpolated")
        self.assertEqual(points[1].x, 20)
        self.assertEqual(points[1].y, 20)

    def test_marks_single_frame_outlier(self) -> None:
        detections = [
            ball(0, 10, 10),
            ball(1, 300, 300),
            ball(2, 12, 12),
        ]

        points = build_ball_track(
            detections,
            fps=30.0,
            config=BallTrackConfig(outlier_jump_px=80),
        )

        self.assertEqual(points[1].status, "outlier")
        self.assertAlmostEqual(points[1].x or 0, 11.0)
        self.assertAlmostEqual(points[1].y or 0, 11.0)

    def test_segments_by_large_frame_gap(self) -> None:
        points = build_ball_track(
            [
                ball(0, 0, 0),
                ball(1, 1, 1),
                ball(2, 2, 2),
                None,
                None,
                None,
                None,
                None,
                None,
                ball(9, 9, 9),
                ball(10, 10, 10),
                ball(11, 11, 11),
            ],
            fps=30.0,
            config=BallTrackConfig(interpolation_limit=0),
        )

        segments = segment_ball_track(
            points,
            BallTrackConfig(max_gap_frames=3, max_gap_ms=150, min_points_per_segment=3),
        )

        self.assertEqual(len(segments), 2)
        self.assertEqual([point.frame_number for point in segments[0]], [0, 1, 2])
        self.assertEqual([point.frame_number for point in segments[1]], [9, 10, 11])


if __name__ == "__main__":
    unittest.main()
