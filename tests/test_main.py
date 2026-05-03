from __future__ import annotations

import unittest

from main import parse_arguments, validate_arguments


class MainArgumentTests(unittest.TestCase):
    def test_parse_arguments_keeps_expected_defaults(self) -> None:
        args = parse_arguments(["--source", "0"])

        self.assertEqual(args.source, "0")
        self.assertEqual(args.tracker, "bytetrack")
        self.assertEqual(args.line_orientation, "horizontal")
        self.assertTrue(args.show_count_line)

    def test_validate_arguments_rejects_invalid_line_ratio(self) -> None:
        args = parse_arguments(["--source", "0", "--line-ratio", "1.0"])

        with self.assertRaisesRegex(ValueError, "--line-ratio"):
            validate_arguments(args)

    def test_validate_arguments_rejects_invalid_tracking_thresholds(self) -> None:
        args = parse_arguments(
            [
                "--source",
                "0",
                "--track-high-thresh",
                "0.20",
                "--track-low-thresh",
                "0.25",
            ]
        )

        with self.assertRaisesRegex(ValueError, "--track-low-thresh cannot be greater"):
            validate_arguments(args)
