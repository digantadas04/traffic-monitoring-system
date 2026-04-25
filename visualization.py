from __future__ import annotations

from typing import Dict, Optional, Tuple

from counter import (
    direction_labels,
    estimate_speed_pixels,
    format_class_counts,
    is_track_reliable,
    summarize_reliable_tracks,
)
from deps import cv2, np
from models import CountStats, TrackState
from utils import color_for_id


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    thickness: int = 2,
    padding: int = 6,
) -> None:
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )
    frame_height, frame_width = frame.shape[:2]

    x = int(np.clip(origin[0], padding, max(padding, frame_width - text_width - padding)))
    y = int(
        np.clip(
            origin[1],
            text_height + padding,
            max(text_height + padding, frame_height - baseline - padding),
        )
    )

    top_left = (max(0, x - padding), max(0, y - text_height - padding))
    bottom_right = (
        min(frame_width - 1, x + text_width + padding),
        min(frame_height - 1, y + baseline + padding),
    )

    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, bg_color, -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
    )


def draw_overlays(
    frame: np.ndarray,
    tracks: Dict[int, TrackState],
    count_stats: CountStats,
    display_ids: Dict[int, int],
    line_position: int,
    line_orientation: str,
    fps: float,
    show_speed: bool,
    min_hits: int,
    min_motion: float,
    min_box_area: int,
    max_stale_frames: int,
    motorcycle_max_stale_frames: int,
    show_count_line: bool,
    roi_polygon: Optional[np.ndarray],
    show_roi: bool,
) -> None:
    frame_height, frame_width = frame.shape[:2]
    forward_label, reverse_label = direction_labels(line_orientation)
    visible_count, visible_class_counts = summarize_reliable_tracks(
        tracks=tracks,
        min_hits=min_hits,
        min_motion=min_motion,
        min_box_area=min_box_area,
        max_stale_frames=max_stale_frames,
        motorcycle_max_stale_frames=motorcycle_max_stale_frames,
    )

    if show_roi and roi_polygon is not None:
        cv2.polylines(frame, [roi_polygon], True, (0, 200, 255), 2)
        roi_label_point = tuple(roi_polygon[0])
        draw_text_with_background(
            frame,
            "ROI",
            (roi_label_point[0], max(24, roi_label_point[1] - 8)),
            0.55,
            (0, 200, 255),
        )

    if show_count_line:
        if line_orientation == "horizontal":
            cv2.line(frame, (0, line_position), (frame_width, line_position), (0, 255, 255), 2)
            draw_text_with_background(frame, "Count Line", (20, max(28, line_position - 10)), 0.55, (0, 255, 255))
            draw_text_with_background(
                frame,
                reverse_label,
                (frame_width - 110, max(28, line_position - 10)),
                0.55,
                (255, 255, 255),
            )
            draw_text_with_background(
                frame,
                forward_label,
                (frame_width - 120, min(frame_height - 28, line_position + 30)),
                0.55,
                (255, 255, 255),
            )
        else:
            cv2.line(frame, (line_position, 0), (line_position, frame_height), (0, 255, 255), 2)
            draw_text_with_background(frame, "Count Line", (line_position + 12, 28), 0.55, (0, 255, 255))
            draw_text_with_background(
                frame,
                reverse_label,
                (max(12, line_position - 90), 58),
                0.55,
                (255, 255, 255),
            )
            draw_text_with_background(
                frame,
                forward_label,
                (min(frame_width - 90, line_position + 16), 58),
                0.55,
                (255, 255, 255),
            )

    draw_text_with_background(frame, f"Counted Crossings: {count_stats.total_count}", (20, 42), 0.82, (0, 255, 0))
    crossed_classes_text = f"Crossed Classes: {format_class_counts(count_stats.class_counts)}"
    draw_text_with_background(frame, crossed_classes_text, (20, 78), 0.62, (255, 255, 255))
    direction_text = f"Directions: {forward_label} {count_stats.forward_count} | {reverse_label} {count_stats.reverse_count}"
    draw_text_with_background(frame, direction_text, (20, 112), 0.62, (255, 255, 255))
    draw_text_with_background(frame, f"Visible Tracks: {visible_count}", (20, 146), 0.68, (255, 255, 255))
    visible_classes_text = f"Visible Classes: {format_class_counts(visible_class_counts)}"
    draw_text_with_background(frame, visible_classes_text, (20, 180), 0.62, (255, 255, 255))
    draw_text_with_background(frame, f"FPS: {fps:.1f}", (20, 214), 0.68, (255, 255, 255))
    draw_text_with_background(frame, "Press ESC to exit", (20, frame_height - 24), 0.62, (255, 255, 255))

    for object_id, track in tracks.items():
        if not is_track_reliable(
            track,
            min_hits,
            min_motion,
            min_box_area,
            max_stale_frames,
            motorcycle_max_stale_frames,
        ):
            continue

        x1, y1, x2, y2 = track.bbox
        color = color_for_id(object_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, track.anchor, 4, color, -1)

        display_id = display_ids.get(object_id, object_id)
        label = f"Vehicle {display_id} | {track.class_name}"
        if show_speed:
            speed = estimate_speed_pixels(track)
            if speed is not None:
                label = f"{label} | {speed:.1f} px/s"

        (label_width, label_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2,
        )
        label_x = int(np.clip(x1, 10, max(10, frame_width - label_width - 10)))
        label_y = max(label_height + 10, y1 - 10)
        label_y = min(label_y, frame_height - baseline - 10)
        draw_text_with_background(frame, label, (label_x, label_y), 0.6, color)
