from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Tuple

from constants import CLASS_SUMMARY_ORDER


@dataclass
class Detection:
    """Single YOLO detection filtered for traffic objects."""

    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    anchor: Tuple[int, int]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class TrackState:
    """State stored for each tracked vehicle."""

    object_id: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    anchor: Tuple[int, int]
    confidence: float
    class_id: int
    class_name: str
    class_scores: Dict[int, float] = field(default_factory=dict)
    hits: int = 1
    disappeared: int = 0
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))
    timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=32))


@dataclass
class CountStats:
    """Aggregated one-time crossing counts."""

    total_count: int = 0
    forward_count: int = 0
    reverse_count: int = 0
    class_counts: Dict[str, int] = field(
        default_factory=lambda: {class_name: 0 for class_name in CLASS_SUMMARY_ORDER}
    )
    forward_class_counts: Dict[str, int] = field(
        default_factory=lambda: {class_name: 0 for class_name in CLASS_SUMMARY_ORDER}
    )
    reverse_class_counts: Dict[str, int] = field(
        default_factory=lambda: {class_name: 0 for class_name in CLASS_SUMMARY_ORDER}
    )
