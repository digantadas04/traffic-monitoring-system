from __future__ import annotations

import argparse
import time
from typing import Optional

from constants import WINDOW_NAME
from counter import direction_labels, format_class_counts, update_vehicle_count
from deps import cv2
from detector import detect_vehicles, load_model, resolve_device
from models import CountStats, TrackState
from tracker import build_tracker
from utils import (
    apply_roi_mask,
    create_roi_polygon,
    create_video_writer,
    parse_roi_points,
    resize_frame,
    resolve_source,
)
from visualization import draw_overlays


def parse_arguments(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local traffic monitoring with OpenCV + YOLOv8.")
    parser.add_argument(
        "--source",
        required=True,
        help="Video path or webcam index. Example: video.mp4 or 0",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model file or model name (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for YOLO NMS.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size for YOLOv8.",
    )
    parser.add_argument(
        "--frame-width",
        type=int,
        default=1280,
        help="Resize frames to this width before processing (0 keeps original size).",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=2,
        help="Run YOLO every N frames and predict track motion in between.",
    )
    parser.add_argument(
        "--tracker",
        choices=["bytetrack", "centroid"],
        default="bytetrack",
        help="Tracking backend to use (default: bytetrack).",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Minimum detection matches before a track is shown and counted.",
    )
    parser.add_argument(
        "--min-box-area",
        type=int,
        default=900,
        help="Ignore very small detections to reduce far-distance noise.",
    )
    parser.add_argument(
        "--min-motion",
        type=float,
        default=4.0,
        help="Minimum motion in pixels before a track is treated as a real vehicle.",
    )
    parser.add_argument(
        "--dedupe-iou",
        type=float,
        default=0.55,
        help="Merge overlapping same-object detections above this IoU before tracking.",
    )
    parser.add_argument(
        "--motorcycle-imgsz",
        type=int,
        default=960,
        help="Higher-resolution second pass for motorcycles. Set 0 to disable it.",
    )
    parser.add_argument(
        "--motorcycle-conf",
        type=float,
        default=0.12,
        help="Confidence threshold for the motorcycle-only detection pass.",
    )
    parser.add_argument(
        "--motorcycle-detect-every",
        type=int,
        default=2,
        help="Run the motorcycle-only pass every N detection frames. Set 0 to disable it.",
    )
    parser.add_argument(
        "--line-ratio",
        type=float,
        default=0.60,
        help="Counting line position as a fraction of frame height or width.",
    )
    parser.add_argument(
        "--line-orientation",
        choices=["horizontal", "vertical"],
        default="horizontal",
        help="Use a horizontal line for up/down traffic or a vertical line for left/right traffic.",
    )
    parser.add_argument(
        "--roi",
        default="",
        help=(
            "Optional normalized ROI polygon points for the road area. "
            'Example: "0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95"'
        ),
    )
    parser.add_argument(
        "--show-roi",
        action="store_true",
        help="Draw the ROI polygon on screen for debugging.",
    )
    parser.add_argument(
        "--max-disappeared",
        type=int,
        default=30,
        help="Frames to keep a centroid track alive without detections.",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=90.0,
        help="Maximum centroid distance used for centroid-track matching.",
    )
    parser.add_argument(
        "--track-high-thresh",
        type=float,
        default=0.25,
        help="ByteTrack high-confidence threshold for first-stage association.",
    )
    parser.add_argument(
        "--track-low-thresh",
        type=float,
        default=0.10,
        help="ByteTrack low-confidence threshold for second-stage association.",
    )
    parser.add_argument(
        "--new-track-thresh",
        type=float,
        default=0.25,
        help="ByteTrack confidence threshold required to start a brand-new track.",
    )
    parser.add_argument(
        "--match-thresh",
        type=float,
        default=0.80,
        help="ByteTrack matching threshold for associating detections to tracks.",
    )
    parser.add_argument(
        "--track-buffer",
        type=int,
        default=30,
        help="ByteTrack buffer size for keeping lost tracks alive through short occlusions.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device. 'auto' uses CUDA when available, otherwise CPU.",
    )
    parser.add_argument(
        "--show-speed",
        action="store_true",
        help="Display approximate speed in pixels per second.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to save the processed video. Example: output.mp4",
    )
    parser.add_argument(
        "--show-count-line",
        dest="show_count_line",
        action="store_true",
        help="Draw the counting line on screen (default: on).",
    )
    parser.add_argument(
        "--hide-count-line",
        dest="show_count_line",
        action="store_false",
        help="Hide the counting line overlay.",
    )
    parser.set_defaults(show_count_line=True)
    return parser.parse_args(argv)


def sync_display_ids(tracks: dict[int, TrackState], display_id_map: dict[int, int]) -> None:
    active_object_ids = set(tracks.keys())

    for object_id in list(display_id_map.keys()):
        if object_id not in active_object_ids:
            del display_id_map[object_id]

    used_display_ids = set(display_id_map.values())
    next_display_id = 1
    for object_id in sorted(active_object_ids):
        if object_id in display_id_map:
            continue

        while next_display_id in used_display_ids:
            next_display_id += 1

        display_id_map[object_id] = next_display_id
        used_display_ids.add(next_display_id)
        next_display_id += 1


def validate_arguments(args: argparse.Namespace) -> None:
    if not 0.0 < args.line_ratio < 1.0:
        raise ValueError("--line-ratio must be between 0 and 1.")
    if args.detect_every < 1:
        raise ValueError("--detect-every must be at least 1.")
    if args.min_hits < 1:
        raise ValueError("--min-hits must be at least 1.")
    if not 0.0 < args.dedupe_iou <= 1.0:
        raise ValueError("--dedupe-iou must be between 0 and 1.")
    if args.motorcycle_detect_every < 0:
        raise ValueError("--motorcycle-detect-every must be 0 or greater.")
    if args.max_disappeared < 1:
        raise ValueError("--max-disappeared must be at least 1.")
    if args.track_buffer < 1:
        raise ValueError("--track-buffer must be at least 1.")
    if not 0.0 < args.track_low_thresh <= 1.0:
        raise ValueError("--track-low-thresh must be between 0 and 1.")
    if not 0.0 < args.track_high_thresh <= 1.0:
        raise ValueError("--track-high-thresh must be between 0 and 1.")
    if args.track_low_thresh > args.track_high_thresh:
        raise ValueError("--track-low-thresh cannot be greater than --track-high-thresh.")
    if not 0.0 < args.new_track_thresh <= 1.0:
        raise ValueError("--new-track-thresh must be between 0 and 1.")
    if not 0.0 < args.match_thresh <= 1.0:
        raise ValueError("--match-thresh must be between 0 and 1.")


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_arguments(argv)
    validate_arguments(args)

    source = resolve_source(args.source)
    model = load_model(args.model)
    device = resolve_device(args.device)
    roi_points = parse_roi_points(args.roi)
    max_stale_frames = max(1, args.detect_every - 1)
    motorcycle_max_stale_frames = (
        max_stale_frames
        if args.motorcycle_imgsz <= 0 or args.motorcycle_detect_every <= 0
        else max(max_stale_frames, (args.detect_every * args.motorcycle_detect_every) - 1)
    )
    counted_ids: set[int] = set()
    display_id_map: dict[int, int] = {}
    count_stats = CountStats()
    writer: Optional[cv2.VideoWriter] = None
    smoothed_fps = 0.0

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source: {args.source}")

    input_fps = capture.get(cv2.CAP_PROP_FPS)
    if input_fps <= 0:
        input_fps = 30.0

    tracker = build_tracker(
        tracker_name=args.tracker,
        frame_rate=input_fps,
        max_disappeared=args.max_disappeared,
        max_distance=args.max_distance,
        track_high_thresh=args.track_high_thresh,
        track_low_thresh=args.track_low_thresh,
        new_track_thresh=args.new_track_thresh,
        match_thresh=args.match_thresh,
        track_buffer=args.track_buffer,
    )
    tracking_conf_threshold = args.track_low_thresh if args.tracker == "bytetrack" else None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    previous_time = time.time()
    frame_index = 0
    detection_frame_index = 0
    try:
        while True:
            grabbed, frame = capture.read()
            if not grabbed:
                break

            frame_index += 1
            frame = resize_frame(frame, args.frame_width)

            current_time = time.time()
            raw_fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time
            smoothed_fps = raw_fps if smoothed_fps == 0 else (0.9 * smoothed_fps) + (0.1 * raw_fps)

            line_position = (
                int(frame.shape[0] * args.line_ratio)
                if args.line_orientation == "horizontal"
                else int(frame.shape[1] * args.line_ratio)
            )
            roi_polygon = create_roi_polygon(roi_points, frame.shape)
            detection_frame = apply_roi_mask(frame, roi_polygon)

            if frame_index % args.detect_every == 0 or not tracker.objects:
                detection_frame_index += 1
                run_motorcycle_pass = (
                    args.motorcycle_imgsz > 0
                    and args.motorcycle_detect_every != 0
                    and ((detection_frame_index - 1) % args.motorcycle_detect_every == 0)
                )
                detections = detect_vehicles(
                    model=model,
                    frame=detection_frame,
                    conf_threshold=args.conf,
                    iou_threshold=args.iou,
                    imgsz=args.imgsz,
                    device=device,
                    min_box_area=args.min_box_area,
                    dedupe_iou=args.dedupe_iou,
                    roi_polygon=roi_polygon,
                    motorcycle_imgsz=args.motorcycle_imgsz,
                    motorcycle_conf=args.motorcycle_conf,
                    run_motorcycle_pass=run_motorcycle_pass,
                    tracking_conf_threshold=tracking_conf_threshold,
                )
                tracks = tracker.update(detections, timestamp=current_time, frame_shape=frame.shape)
            else:
                tracks = tracker.predict(frame.shape, timestamp=current_time)

            sync_display_ids(tracks, display_id_map)

            update_vehicle_count(
                tracks=tracks,
                line_position=line_position,
                line_orientation=args.line_orientation,
                counted_ids=counted_ids,
                min_hits=args.min_hits,
                min_motion=args.min_motion,
                min_box_area=args.min_box_area,
                max_stale_frames=max_stale_frames,
                motorcycle_max_stale_frames=motorcycle_max_stale_frames,
                count_stats=count_stats,
            )

            draw_overlays(
                frame=frame,
                tracks=tracks,
                count_stats=count_stats,
                line_position=line_position,
                line_orientation=args.line_orientation,
                fps=smoothed_fps,
                show_speed=args.show_speed,
                min_hits=args.min_hits,
                min_motion=args.min_motion,
                min_box_area=args.min_box_area,
                max_stale_frames=max_stale_frames,
                motorcycle_max_stale_frames=motorcycle_max_stale_frames,
                show_count_line=args.show_count_line,
                roi_polygon=roi_polygon,
                show_roi=args.show_roi,
                display_ids=display_id_map,
            )

            if writer is None and args.output:
                frame_size = (frame.shape[1], frame.shape[0])
                writer = create_video_writer(args.output, input_fps, frame_size)

            if writer is not None:
                writer.write(frame)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    forward_label, reverse_label = direction_labels(args.line_orientation)
    print("Processing complete.")
    print(f"Total vehicles counted: {count_stats.total_count}")
    print(f"{forward_label}: {count_stats.forward_count} | {reverse_label}: {count_stats.reverse_count}")
    print(f"Per-class counts: {format_class_counts(count_stats.class_counts)}")


if __name__ == "__main__":
    main()
