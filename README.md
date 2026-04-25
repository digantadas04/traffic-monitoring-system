# Traffic Monitoring System

Local traffic monitoring project built with OpenCV and YOLOv8.

## Project Structure

- `main.py` keeps the CLI arguments and the top-level runtime loop
- `detector.py` handles YOLO loading, device selection, vehicle detection, and detection deduplication
- `tracker.py` contains the centroid-based multi-object tracker
- `counter.py` contains the crossing-count logic, track reliability checks, and summary helpers
- `visualization.py` draws the HUD, labels, and boxes on each frame
- `utils.py` provides shared helpers for ROI parsing, geometry, frame resizing, and video writing
- `models.py` stores the shared dataclasses used across modules
- `constants.py` stores common class labels and display constants
- `thresholds.py` keeps the class-specific filtering thresholds in one place

## Features

- Reads from a video file or webcam
- Detects `car`, `motorcycle`, `bus`, and `truck`
- Displays `bus` and `truck` as `heavy_vehicle` on screen for more stable labels
- Supports an optional polygon ROI mask to focus on the road area only
- Tracks each vehicle with a unique ID using ByteTrack by default
- Shows the counting line by default
- Counts vehicles once when they cross the line
- Splits crossing counts by direction: `up/down` for horizontal mode and `left/right` for vertical mode
- Shows per-class crossed counts and per-class visible counts
- Shows bounding boxes, IDs, FPS, and live summary overlays
- Optionally saves the processed output video
- Optionally shows approximate speed in pixels per second

## Install

```bash
pip install -r requirements.txt
```

## Run With A Video File

```bash
python main.py --source path/to/video.mp4
```

## Run With A Webcam

```bash
python main.py --source 0
```

## Save The Output Video

```bash
python main.py --source path/to/video.mp4 --output output.mp4
```

## Show Approximate Speed

```bash
python main.py --source path/to/video.mp4 --show-speed
```

## Use An ROI Mask

The ROI expects normalized polygon points in the format `x,y x,y x,y ...`.

```bash
python main.py --source path/to/video.mp4 --roi "0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95" --show-roi
```

This is useful for ignoring sidewalks, buildings, sky, and other irrelevant regions.

## Faster Playback On CPU

The app now uses two speed optimizations by default:

- frames are resized to `1280` pixels wide before processing
- YOLO runs every `2` frames and track motion is predicted in between
- motorcycles get a cropped second pass every second detection frame to improve bike detection without scanning the whole frame at full resolution

ByteTrack is the default tracker. If you want the older lightweight tracker for comparison, run:

```bash
python main.py --source path/to/video.mp4 --tracker centroid
```

If the video is still slow on your laptop, try:

```bash
python main.py --source path/to/video.mp4 --frame-width 960 --detect-every 3 --imgsz 512
```

If you have an NVIDIA GPU, you can force CUDA:

```bash
python main.py --source path/to/video.mp4 --device cuda
```

## Helpful Options

- `--model yolov8n.pt` to change the YOLOv8 weights
- `--conf 0.45` to adjust confidence threshold
- `--iou 0.45` to adjust NMS IoU threshold
- `--frame-width 1280` to resize frames before detection
- `--detect-every 2` to reduce how often YOLO runs
- `--tracker bytetrack` to use ByteTrack or `--tracker centroid` to use the original centroid tracker
- `--min-hits 3` to hide one-frame or unstable tracks
- `--min-box-area 900` to ignore tiny far-away detections
- `--min-motion 4` to suppress static false positives like signs
- `--dedupe-iou 0.55` to merge overlapping duplicate detections before tracking
- `--motorcycle-imgsz 1280` to enable a higher-resolution second pass just for motorcycles
- `--motorcycle-conf 0.15` to relax the motorcycle-only pass confidence threshold
- `--motorcycle-detect-every 2` to run the motorcycle-only pass every second detection frame
- `--line-ratio 0.60` to move the counting line
- `--line-orientation vertical` to count left/right traffic with a vertical line
- `--roi "0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95"` to limit detections to a road polygon
- `--show-roi` to draw the ROI polygon on screen for debugging
- `--hide-count-line` to hide the counting line overlay if you do not want it visible
- `--track-high-thresh 0.25` to tune ByteTrack's first association pass
- `--track-low-thresh 0.10` to let ByteTrack recover tracks from weaker detections
- `--new-track-thresh 0.25` to control when ByteTrack starts a new ID
- `--match-thresh 0.80` to tune ByteTrack association strictness
- `--track-buffer 30` to keep ByteTrack IDs alive through short occlusions
- `--max-distance 90` to tune ID matching for the centroid tracker
- `--max-disappeared 30` to keep centroid tracks alive without detections

Press `ESC` to close the window.

On the first run, Ultralytics may download `yolov8n.pt` automatically if it is not already available locally.
