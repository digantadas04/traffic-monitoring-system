from __future__ import annotations

from typing import Tuple


def effective_detection_conf_threshold(class_id: int, base_conf_threshold: float) -> float:
    if class_id == 3:
        return max(0.20, base_conf_threshold * 0.55)
    return base_conf_threshold


def effective_min_box_area(class_id: int, base_min_box_area: int) -> int:
    if class_id == 3:
        return max(120, int(base_min_box_area * 0.35))
    return base_min_box_area


def effective_track_thresholds(
    class_id: int,
    base_min_hits: int,
    base_min_motion: float,
    base_min_box_area: int,
) -> Tuple[int, float, int]:
    if class_id == 3:
        return (
            max(1, base_min_hits - 2),
            0.0,
            effective_min_box_area(class_id, base_min_box_area),
        )

    return base_min_hits, base_min_motion, base_min_box_area

