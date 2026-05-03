# Traffic Monitoring System

Traffic Monitoring System is a local computer-vision project for detecting, tracking, and counting vehicles from a video file or webcam feed using OpenCV and YOLOv8.

It is designed as a practical starter repo for traffic analytics experiments: you can run it on recorded road footage, define a road-only ROI, count vehicles by direction, and save an annotated output video.

## Features

- Detects `car`, `motorcycle`, `bus`, and `truck`
- Normalizes `bus` and `truck` into a shared `heavy_vehicle` class for more stable counting
- Tracks vehicles with ByteTrack by default, with a centroid tracker fallback
- Counts one-time line crossings in both directions
- Supports horizontal or vertical counting lines
- Supports an optional polygon ROI to ignore sidewalks, sky, and non-road regions
- Shows live overlays for FPS, track IDs, visible vehicles, and counted totals
- Optionally estimates approximate speed in pixels per second
- Optionally saves processed output video

## Requirements

- Python `3.10+`
- A webcam or a video file for input
- CPU is enough to run the project; an NVIDIA GPU helps for faster inference

## Quickstart

Install with `requirements.txt`:

```bash
pip install -r requirements.txt
```

Or install it as a local project and use the console command:

```bash
pip install .
traffic-monitor --source path/to/video.mp4
```

## Run Examples

Run with a video file:

```bash
python main.py --source path/to/video.mp4
```

Run with a webcam:

```bash
python main.py --source 0
```

Save annotated output:

```bash
python main.py --source path/to/video.mp4 --output outputs/output.mp4
```

Show approximate speed:

```bash
python main.py --source path/to/video.mp4 --show-speed
```

Use a road ROI:

```bash
python main.py --source path/to/video.mp4 --roi "0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95" --show-roi
```

The ROI expects normalized polygon points in the format `x,y x,y x,y ...`.

## Performance Notes

The default configuration already applies a few practical speed optimizations:

- frames are resized to `1280` pixels wide before detection
- YOLO runs every `2` frames while the tracker predicts motion in between
- motorcycles can use a focused second-pass detection crop for better recall

If you need a lighter CPU setup, try:

```bash
python main.py --source path/to/video.mp4 --frame-width 960 --detect-every 3 --imgsz 512
```

If you have an NVIDIA GPU, you can force CUDA:

```bash
python main.py --source path/to/video.mp4 --device cuda
```

## Helpful Options

- `--tracker centroid` to use the lighter centroid tracker instead of ByteTrack
- `--conf 0.45` and `--iou 0.45` to tune detection filtering
- `--line-ratio 0.60` to move the counting line
- `--line-orientation vertical` to count left/right traffic
- `--roi "0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95"` to limit detections to a road polygon
- `--hide-count-line` to hide the counting overlay line
- `--show-roi` to display the ROI polygon for debugging
- `--output outputs/output.mp4` to save the annotated result

Press `ESC` to close the window.

## Project Structure

- `main.py` contains the CLI, validation, and top-level runtime loop
- `detector.py` loads YOLO and performs vehicle detection plus deduplication
- `tracker.py` provides the ByteTrack adapter and the centroid fallback tracker
- `counter.py` handles reliability checks, line-crossing logic, and summaries
- `visualization.py` renders boxes, labels, counts, and overlays
- `utils.py` contains ROI, geometry, frame, and output helpers
- `models.py` contains the shared dataclasses
- `constants.py` and `thresholds.py` centralize labels and tuning logic

## Development

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

Basic CI is included through GitHub Actions in `.github/workflows/ci.yml`.

## Notes

- The repo currently keeps `yolov8n.pt` in the root for convenience.
- If the weight file is missing, Ultralytics can download it on first run.
- Large sample videos are intentionally not committed to keep the repository lightweight.
