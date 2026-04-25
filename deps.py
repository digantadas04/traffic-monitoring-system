from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd().resolve()))

try:
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install the required packages with "
        "`pip install opencv-python ultralytics torch`."
    ) from exc

