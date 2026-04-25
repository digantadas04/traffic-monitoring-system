from __future__ import annotations

from typing import Dict, Optional, Tuple

from constants import CLASS_SHORT_LABELS, CLASS_SUMMARY_ORDER
from models import CountStats, TrackState
from thresholds import effective_track_thresholds
from utils import bbox_area, euclidean_distance


def direction_labels(line_orientation: str) -> Tuple[str, str]:
    if line_orientation == "horizontal":
        return "Down", "Up"
    return "Right", "Left"


def update_vehicle_count(
    tracks: Dict[int, TrackState],
    line_position: int,
    line_orientation: str,
    counted_ids: set[int],
    min_hits: int,
    min_motion: float,
    min_box_area: int,
    max_stale_frames: int,
    motorcycle_max_stale_frames: int,
    count_stats: CountStats,
) -> None:
    for object_id, track in tracks.items():
        if object_id in counted_ids or len(track.trail) < 2:
            continue
        if not is_track_reliable(
            track,
            min_hits,
            min_motion,
            min_box_area,
            max_stale_frames,
            motorcycle_max_stale_frames,
        ):
            continue

        if line_orientation == "horizontal":
            previous_value = track.trail[-2][1]
            current_value = track.trail[-1][1]
        else:
            previous_value = track.trail[-2][0]
            current_value = track.trail[-1][0]

        forward_cross = previous_value < line_position <= current_value
        reverse_cross = previous_value > line_position >= current_value

        if not (forward_cross or reverse_cross):
            continue

        counted_ids.add(object_id)
        count_stats.total_count += 1
        count_stats.class_counts[track.class_name] += 1

        if forward_cross:
            count_stats.forward_count += 1
            count_stats.forward_class_counts[track.class_name] += 1
        else:
            count_stats.reverse_count += 1
            count_stats.reverse_class_counts[track.class_name] += 1


def estimate_speed_pixels(track: TrackState, sample_window: int = 6) -> Optional[float]:
    if len(track.trail) < 2 or len(track.timestamps) < 2:
        return None

    window = min(sample_window, len(track.trail))
    trail_points = list(track.trail)
    time_points = list(track.timestamps)

    start_point = trail_points[-window]
    end_point = trail_points[-1]
    start_time = time_points[-window]
    end_time = time_points[-1]

    time_delta = end_time - start_time
    if time_delta <= 0:
        return None

    distance = euclidean_distance(start_point, end_point)
    return distance / time_delta


def estimate_track_velocity(track: TrackState, sample_window: int = 4) -> Tuple[int, int]:
    if len(track.trail) < 2:
        return 0, 0

    trail_points = list(track.trail)
    window = min(sample_window, len(trail_points) - 1)
    recent_points = trail_points[-(window + 1) :]

    dx_values = []
    dy_values = []
    for start_point, end_point in zip(recent_points[:-1], recent_points[1:]):
        dx_values.append(end_point[0] - start_point[0])
        dy_values.append(end_point[1] - start_point[1])

    average_dx = int(round(sum(dx_values) / len(dx_values))) if dx_values else 0
    average_dy = int(round(sum(dy_values) / len(dy_values))) if dy_values else 0
    return average_dx, average_dy


def track_motion_distance(track: TrackState, sample_window: int = 6) -> float:
    if len(track.trail) < 2:
        return 0.0

    trail_points = list(track.trail)
    window = min(sample_window, len(trail_points))
    start_point = trail_points[-window]
    end_point = trail_points[-1]
    return euclidean_distance(start_point, end_point)


def is_track_reliable(
    track: TrackState,
    min_hits: int,
    min_motion: float,
    min_box_area: int,
    max_stale_frames: int,
    motorcycle_max_stale_frames: int,
) -> bool:
    required_hits, required_motion, required_box_area = effective_track_thresholds(
        track.class_id,
        min_hits,
        min_motion,
        min_box_area,
    )
    allowed_stale_frames = (
        motorcycle_max_stale_frames if track.class_id == 3 else max_stale_frames
    )
    return (
        track.hits >= required_hits
        and bbox_area(track.bbox) >= required_box_area
        and track_motion_distance(track) >= required_motion
        and track.disappeared <= allowed_stale_frames
    )


def make_class_count_map() -> Dict[str, int]:
    return {class_name: 0 for class_name in CLASS_SUMMARY_ORDER}


def format_class_counts(class_counts: Dict[str, int]) -> str:
    return " | ".join(
        f"{CLASS_SHORT_LABELS[class_name]} {class_counts.get(class_name, 0)}"
        for class_name in CLASS_SUMMARY_ORDER
    )


def summarize_reliable_tracks(
    tracks: Dict[int, TrackState],
    min_hits: int,
    min_motion: float,
    min_box_area: int,
    max_stale_frames: int,
    motorcycle_max_stale_frames: int,
) -> Tuple[int, Dict[str, int]]:
    class_counts = make_class_count_map()
    total = 0

    for track in tracks.values():
        if not is_track_reliable(
            track,
            min_hits,
            min_motion,
            min_box_area,
            max_stale_frames,
            motorcycle_max_stale_frames,
        ):
            continue
        total += 1
        class_counts[track.class_name] += 1

    return total, class_counts
