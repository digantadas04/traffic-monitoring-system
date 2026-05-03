from __future__ import annotations

import unittest

from utils import compute_iou, parse_roi_points, shift_bbox


class UtilsTests(unittest.TestCase):
    def test_parse_roi_points_accepts_semicolon_separator(self) -> None:
        points = parse_roi_points("0.10,0.90;0.30,0.50 0.70,0.50 0.90,0.90")

        self.assertEqual(
            points,
            [(0.10, 0.90), (0.30, 0.50), (0.70, 0.50), (0.90, 0.90)],
        )

    def test_parse_roi_points_rejects_out_of_range_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalized between 0 and 1"):
            parse_roi_points("1.2,0.5 0.3,0.4 0.8,0.6")

    def test_compute_iou_returns_expected_overlap(self) -> None:
        score = compute_iou((0, 0, 10, 10), (5, 5, 15, 15))

        self.assertAlmostEqual(score, 25 / 175)

    def test_shift_bbox_clamps_box_inside_frame(self) -> None:
        shifted = shift_bbox((70, 40, 100, 80), dx=30, dy=20, frame_width=110, frame_height=90)

        self.assertEqual(shifted, (80, 50, 109, 89))
