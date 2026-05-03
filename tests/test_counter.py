from __future__ import annotations

from collections import deque
import unittest

from counter import estimate_speed_pixels, summarize_reliable_tracks, update_vehicle_count
from models import CountStats, TrackState


def make_track(
    *,
    object_id: int = 1,
    class_id: int = 2,
    class_name: str = "car",
    bbox: tuple[int, int, int, int] = (0, 0, 60, 60),
    hits: int = 3,
    disappeared: int = 0,
    trail: list[tuple[int, int]] | None = None,
    timestamps: list[float] | None = None,
) -> TrackState:
    return TrackState(
        object_id=object_id,
        bbox=bbox,
        centroid=(30, 30),
        anchor=(30, bbox[3]),
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
        hits=hits,
        disappeared=disappeared,
        trail=deque(trail or [(20, 40), (20, 75)], maxlen=32),
        timestamps=deque(timestamps or [0.0, 1.0], maxlen=32),
    )


class CounterTests(unittest.TestCase):
    def test_update_vehicle_count_counts_forward_cross_once(self) -> None:
        track = make_track()
        tracks = {track.object_id: track}
        counted_ids: set[int] = set()
        count_stats = CountStats()

        update_vehicle_count(
            tracks=tracks,
            line_position=60,
            line_orientation="horizontal",
            counted_ids=counted_ids,
            min_hits=3,
            min_motion=4.0,
            min_box_area=900,
            max_stale_frames=1,
            motorcycle_max_stale_frames=1,
            count_stats=count_stats,
        )

        self.assertEqual(count_stats.total_count, 1)
        self.assertEqual(count_stats.forward_count, 1)
        self.assertEqual(count_stats.reverse_count, 0)
        self.assertEqual(count_stats.class_counts["car"], 1)
        self.assertIn(track.object_id, counted_ids)

    def test_estimate_speed_pixels_uses_distance_over_time(self) -> None:
        track = make_track(
            trail=[(0, 0), (3, 4), (6, 8)],
            timestamps=[0.0, 1.0, 2.0],
        )

        speed = estimate_speed_pixels(track, sample_window=3)

        self.assertIsNotNone(speed)
        self.assertAlmostEqual(speed or 0.0, 5.0)

    def test_summarize_reliable_tracks_filters_unreliable_entries(self) -> None:
        reliable_track = make_track(object_id=1)
        stale_track = make_track(object_id=2, disappeared=5)

        total, class_counts = summarize_reliable_tracks(
            tracks={1: reliable_track, 2: stale_track},
            min_hits=3,
            min_motion=4.0,
            min_box_area=900,
            max_stale_frames=1,
            motorcycle_max_stale_frames=1,
        )

        self.assertEqual(total, 1)
        self.assertEqual(class_counts["car"], 1)
