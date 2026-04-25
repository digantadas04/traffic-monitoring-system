from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

from deps import cv2, np


def resolve_source(source_text: str) -> Union[int, str]:
    source_text = source_text.strip()
    if source_text.isdigit():
        return int(source_text)

    source_path = Path(source_text)
    if not source_path.exists():
        raise FileNotFoundError(f"Input source not found: {source_path}")
    return str(source_path)


def parse_roi_points(roi_text: str) -> Optional[List[Tuple[float, float]]]:
    roi_text = roi_text.strip()
    if not roi_text:
        return None

    points: List[Tuple[float, float]] = []
    for raw_point in roi_text.replace(";", " ").split():
        try:
            x_text, y_text = raw_point.split(",", maxsplit=1)
            x = float(x_text)
            y = float(y_text)
        except ValueError as exc:
            raise ValueError(
                "--roi must use normalized points like "
                '"0.05,0.95 0.30,0.55 0.70,0.55 0.98,0.95"'
            ) from exc

        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
            raise ValueError("--roi points must be normalized between 0 and 1.")

        points.append((x, y))

    if len(points) < 3:
        raise ValueError("--roi needs at least 3 points.")

    return points


def create_video_writer(
    output_path: str,
    fps: float,
    frame_size: Tuple[int, int],
) -> Optional[cv2.VideoWriter]:
    if not output_path:
        return None

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps if fps > 0 else 30.0, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create output video: {output}")
    return writer


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0 or frame.shape[1] <= target_width:
        return frame

    scale = target_width / frame.shape[1]
    target_height = int(frame.shape[0] * scale)
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def create_roi_polygon(
    roi_points: Optional[List[Tuple[float, float]]],
    frame_shape: Tuple[int, int, int],
) -> Optional[np.ndarray]:
    if roi_points is None:
        return None

    frame_height, frame_width = frame_shape[:2]
    scaled_points = [
        (
            int(np.clip(round(x_ratio * (frame_width - 1)), 0, frame_width - 1)),
            int(np.clip(round(y_ratio * (frame_height - 1)), 0, frame_height - 1)),
        )
        for x_ratio, y_ratio in roi_points
    ]
    return np.array(scaled_points, dtype=np.int32)


def apply_roi_mask(frame: np.ndarray, roi_polygon: Optional[np.ndarray]) -> np.ndarray:
    if roi_polygon is None:
        return frame

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [roi_polygon], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


def crop_motorcycle_search_area(
    frame: np.ndarray,
    roi_polygon: Optional[np.ndarray],
) -> Tuple[np.ndarray, int, int]:
    frame_height, frame_width = frame.shape[:2]

    if roi_polygon is not None:
        x, y, width, height = cv2.boundingRect(roi_polygon)
        margin_x = max(20, int(width * 0.05))
        margin_y = max(20, int(height * 0.08))
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(frame_width, x + width + margin_x)
        y2 = min(frame_height, y + height + margin_y)
    else:
        x1 = 0
        y1 = int(frame_height * 0.30)
        x2 = frame_width
        y2 = frame_height

    cropped = frame[y1:y2, x1:x2]
    if cropped.size == 0:
        return frame, 0, 0

    return cropped, x1, y1


def bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> int:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    return inter_width * inter_height


def point_in_polygon(point: Tuple[int, int], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def euclidean_distance(point_a: Tuple[int, int], point_b: Tuple[int, int]) -> float:
    return ((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2) ** 0.5


def shift_point(
    point: Tuple[int, int],
    dx: int,
    dy: int,
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int]:
    new_x = int(np.clip(point[0] + dx, 0, frame_width - 1))
    new_y = int(np.clip(point[1] + dy, 0, frame_height - 1))
    return new_x, new_y


def shift_bbox(
    bbox: Tuple[int, int, int, int],
    dx: int,
    dy: int,
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    new_x1 = int(np.clip(x1 + dx, 0, max(0, frame_width - box_width)))
    new_y1 = int(np.clip(y1 + dy, 0, max(0, frame_height - box_height)))
    new_x2 = min(frame_width - 1, new_x1 + box_width)
    new_y2 = min(frame_height - 1, new_y1 + box_height)
    return new_x1, new_y1, new_x2, new_y2


def color_for_id(object_id: int) -> Tuple[int, int, int]:
    palette = [
        (255, 99, 71),
        (60, 179, 113),
        (30, 144, 255),
        (238, 130, 238),
        (255, 215, 0),
        (0, 206, 209),
        (255, 140, 0),
        (154, 205, 50),
    ]
    return palette[object_id % len(palette)]

