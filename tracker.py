from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from constants import TRACK_CLASS_NAMES
from counter import estimate_track_velocity
from deps import np
from models import Detection, TrackState
from utils import compute_iou, euclidean_distance, shift_bbox, shift_point


def _canonicalize_class_id(raw_class_id: float | int) -> int:
    class_id = int(round(float(raw_class_id)))
    if class_id in TRACK_CLASS_NAMES:
        return class_id
    if class_id in {5, 7}:
        return 57
    return 2


def _centroid_and_anchor(bbox: Tuple[int, int, int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2), ((x1 + x2) // 2, y2)


class _ByteTrackDetections:
    """Minimal Ultralytics-like detections wrapper for feeding custom detections into ByteTrack."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index) -> "_ByteTrackDetections":
        xyxy = np.asarray(self.xyxy[index], dtype=np.float32).reshape(-1, 4)
        conf = np.asarray(self.conf[index], dtype=np.float32).reshape(-1)
        cls = np.asarray(self.cls[index], dtype=np.float32).reshape(-1)
        return _ByteTrackDetections(xyxy, conf, cls)

    @property
    def xywh(self) -> np.ndarray:
        if len(self.xyxy) == 0:
            return np.empty((0, 4), dtype=np.float32)

        xywh = self.xyxy.copy()
        xywh[:, 2] = xywh[:, 2] - xywh[:, 0]
        xywh[:, 3] = xywh[:, 3] - xywh[:, 1]
        xywh[:, 0] = xywh[:, 0] + (xywh[:, 2] / 2.0)
        xywh[:, 1] = xywh[:, 1] + (xywh[:, 3] / 2.0)
        return xywh


class CentroidTracker:
    """
    Simple multi-object tracker.

    Matching uses centroid distance plus IoU, which keeps IDs more stable than
    raw centroid distance alone while staying lightweight and easy to follow.
    """

    def __init__(
        self,
        max_disappeared: int = 30,
        max_distance: float = 90.0,
        history_size: int = 32,
    ) -> None:
        self.next_object_id = 0
        self.objects: Dict[int, TrackState] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.history_size = history_size

    def register(self, detection: Detection, timestamp: float) -> None:
        track = TrackState(
            object_id=self.next_object_id,
            bbox=detection.bbox,
            centroid=detection.centroid,
            anchor=detection.anchor,
            confidence=detection.confidence,
            class_id=detection.class_id,
            class_name=detection.class_name,
            class_scores={detection.class_id: detection.confidence},
            hits=1,
            trail=deque(maxlen=self.history_size),
            timestamps=deque(maxlen=self.history_size),
        )
        track.trail.append(detection.anchor)
        track.timestamps.append(timestamp)
        self.objects[self.next_object_id] = track
        self.next_object_id += 1

    def deregister(self, object_id: int) -> None:
        self.objects.pop(object_id, None)

    def update(
        self,
        detections: List[Detection],
        timestamp: float,
        frame_shape: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[int, TrackState]:
        if not detections:
            for object_id in list(self.objects.keys()):
                self.objects[object_id].disappeared += 1
                if self.objects[object_id].disappeared > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if not self.objects:
            for detection in detections:
                self.register(detection, timestamp)
            return self.objects

        object_ids = list(self.objects.keys())
        existing_tracks = [self.objects[object_id] for object_id in object_ids]

        candidate_pairs: List[Tuple[float, int, int]] = []
        for row, track in enumerate(existing_tracks):
            for col, detection in enumerate(detections):
                distance = euclidean_distance(track.centroid, detection.centroid)
                iou = compute_iou(track.bbox, detection.bbox)

                if distance > self.max_distance and iou < 0.10:
                    continue

                class_penalty = 0.0 if track.class_id == detection.class_id else self.max_distance * 0.35
                cost = distance - (iou * self.max_distance) + class_penalty
                candidate_pairs.append((cost, row, col))

        candidate_pairs.sort(key=lambda item: item[0])

        matched_rows = set()
        matched_cols = set()

        for _, row, col in candidate_pairs:
            if row in matched_rows or col in matched_cols:
                continue

            object_id = object_ids[row]
            self._update_track(object_id, detections[col], timestamp)
            matched_rows.add(row)
            matched_cols.add(col)

        unmatched_rows = set(range(len(existing_tracks))) - matched_rows
        unmatched_cols = set(range(len(detections))) - matched_cols

        for row in unmatched_rows:
            object_id = object_ids[row]
            self.objects[object_id].disappeared += 1
            if self.objects[object_id].disappeared > self.max_disappeared:
                self.deregister(object_id)

        for col in unmatched_cols:
            self.register(detections[col], timestamp)

        return self.objects

    def _update_track(self, object_id: int, detection: Detection, timestamp: float) -> None:
        track = self.objects[object_id]
        track.bbox = detection.bbox
        track.centroid = detection.centroid
        track.anchor = detection.anchor
        track.confidence = detection.confidence
        track.class_scores[detection.class_id] = (
            track.class_scores.get(detection.class_id, 0.0) + detection.confidence
        )
        stable_class_id = max(track.class_scores, key=track.class_scores.get)
        track.class_id = stable_class_id
        track.class_name = TRACK_CLASS_NAMES[stable_class_id]
        track.hits += 1
        track.disappeared = 0
        track.trail.append(detection.anchor)
        track.timestamps.append(timestamp)

    def predict(self, frame_shape: Tuple[int, int, int], timestamp: float) -> Dict[int, TrackState]:
        frame_height, frame_width = frame_shape[:2]

        for object_id in list(self.objects.keys()):
            track = self.objects[object_id]
            dx, dy = estimate_track_velocity(track)

            track.bbox = shift_bbox(track.bbox, dx, dy, frame_width, frame_height)
            track.centroid = shift_point(track.centroid, dx, dy, frame_width, frame_height)
            track.anchor = shift_point(track.anchor, dx, dy, frame_width, frame_height)
            track.disappeared += 1

            if track.disappeared > self.max_disappeared:
                self.deregister(object_id)

        return self.objects


class ByteTrackTracker:
    """Adapter that keeps the project track state shape while delegating association to ByteTrack."""

    def __init__(
        self,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.25,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        frame_rate: float = 30.0,
        history_size: int = 32,
        fuse_score: bool = True,
    ) -> None:
        from ultralytics.trackers.basetrack import TrackState as ByteTrackState
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._byte_track_state = ByteTrackState
        self._tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=track_high_thresh,
                track_low_thresh=track_low_thresh,
                new_track_thresh=new_track_thresh,
                match_thresh=match_thresh,
                track_buffer=track_buffer,
                fuse_score=fuse_score,
            ),
            frame_rate=max(1, int(round(frame_rate))),
        )
        self.objects: Dict[int, TrackState] = {}
        self.history_size = history_size
        self.max_disappeared = track_buffer
        self.frame_shape: Optional[Tuple[int, int, int]] = None

    def _set_frame_shape(self, frame_shape: Optional[Tuple[int, int, int]]) -> None:
        if frame_shape is not None:
            self.frame_shape = frame_shape

    def _convert_detections(self, detections: List[Detection]) -> _ByteTrackDetections:
        if not detections:
            return _ByteTrackDetections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )

        return _ByteTrackDetections(
            xyxy=np.asarray([detection.bbox for detection in detections], dtype=np.float32),
            conf=np.asarray([detection.confidence for detection in detections], dtype=np.float32),
            cls=np.asarray([detection.class_id for detection in detections], dtype=np.float32),
        )

    def _track_bbox(self, internal_track) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = np.rint(np.asarray(internal_track.xyxy, dtype=np.float32)).astype(int).tolist()

        if self.frame_shape is not None:
            frame_height, frame_width = self.frame_shape[:2]
            x1 = int(np.clip(x1, 0, max(0, frame_width - 1)))
            y1 = int(np.clip(y1, 0, max(0, frame_height - 1)))
            x2 = int(np.clip(x2, 0, max(0, frame_width - 1)))
            y2 = int(np.clip(y2, 0, max(0, frame_height - 1)))

        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1

        return x1, y1, x2, y2

    def _active_internal_tracks(self) -> List:
        return [
            track
            for track in self._tracker.tracked_stracks
            if track.is_activated and track.state == self._byte_track_state.Tracked
        ]

    def _sync_detected_track(self, internal_track, timestamp: float) -> None:
        object_id = int(internal_track.track_id)
        bbox = self._track_bbox(internal_track)
        centroid, anchor = _centroid_and_anchor(bbox)
        class_id = _canonicalize_class_id(internal_track.cls)
        confidence = float(internal_track.score)

        track = self.objects.get(object_id)
        if track is None:
            trail = deque(maxlen=self.history_size)
            timestamps = deque(maxlen=self.history_size)
            trail.append(anchor)
            timestamps.append(timestamp)
            self.objects[object_id] = TrackState(
                object_id=object_id,
                bbox=bbox,
                centroid=centroid,
                anchor=anchor,
                confidence=confidence,
                class_id=class_id,
                class_name=TRACK_CLASS_NAMES[class_id],
                class_scores={class_id: confidence},
                hits=max(1, int(getattr(internal_track, "tracklet_len", 0)) + 1),
                trail=trail,
                timestamps=timestamps,
            )
            return

        track.bbox = bbox
        track.centroid = centroid
        track.anchor = anchor
        track.confidence = confidence
        track.class_scores[class_id] = track.class_scores.get(class_id, 0.0) + confidence
        stable_class_id = max(track.class_scores, key=track.class_scores.get)
        track.class_id = stable_class_id
        track.class_name = TRACK_CLASS_NAMES[stable_class_id]
        track.hits += 1
        track.disappeared = 0
        track.trail.append(anchor)
        track.timestamps.append(timestamp)

    def _sync_predicted_track(self, internal_track) -> None:
        object_id = int(internal_track.track_id)
        track = self.objects.get(object_id)
        if track is None:
            return

        bbox = self._track_bbox(internal_track)
        centroid, anchor = _centroid_and_anchor(bbox)
        track.bbox = bbox
        track.centroid = centroid
        track.anchor = anchor
        track.confidence = float(internal_track.score)
        track.disappeared += 1

    def _prune_objects(self, known_ids: set[int], removed_ids: set[int]) -> None:
        for object_id in list(self.objects.keys()):
            if object_id in removed_ids:
                self.objects.pop(object_id, None)
                continue

            if object_id not in known_ids:
                self.objects.pop(object_id, None)

    def update(
        self,
        detections: List[Detection],
        timestamp: float,
        frame_shape: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[int, TrackState]:
        self._set_frame_shape(frame_shape)
        self._tracker.update(self._convert_detections(detections))

        active_tracks = {int(track.track_id): track for track in self._active_internal_tracks()}
        lost_tracks = {int(track.track_id): track for track in self._tracker.lost_stracks}
        removed_ids = {int(track.track_id) for track in self._tracker.removed_stracks}

        for internal_track in active_tracks.values():
            self._sync_detected_track(internal_track, timestamp)

        for object_id, internal_track in lost_tracks.items():
            if object_id not in active_tracks:
                self._sync_predicted_track(internal_track)

        known_ids = set(active_tracks) | set(lost_tracks)
        self._prune_objects(known_ids=known_ids, removed_ids=removed_ids)
        return self.objects

    def predict(self, frame_shape: Tuple[int, int, int], timestamp: float) -> Dict[int, TrackState]:
        self._set_frame_shape(frame_shape)
        self._tracker.frame_id += 1

        tracked_pool = self._active_internal_tracks()
        lost_pool = list(self._tracker.lost_stracks)
        strack_pool = self._tracker.joint_stracks(tracked_pool, lost_pool)
        if strack_pool:
            self._tracker.multi_predict(strack_pool)

        active_ids = set()
        for internal_track in tracked_pool:
            object_id = int(internal_track.track_id)
            active_ids.add(object_id)
            self._sync_predicted_track(internal_track)

        expired_lost_ids = set()
        for internal_track in lost_pool:
            object_id = int(internal_track.track_id)
            self._sync_predicted_track(internal_track)
            if self._tracker.frame_id - internal_track.end_frame > self._tracker.max_frames_lost:
                internal_track.mark_removed()
                expired_lost_ids.add(object_id)

        if expired_lost_ids:
            self._tracker.lost_stracks = [
                track for track in self._tracker.lost_stracks if int(track.track_id) not in expired_lost_ids
            ]
            self._tracker.removed_stracks.extend(
                [track for track in lost_pool if int(track.track_id) in expired_lost_ids]
            )
            if len(self._tracker.removed_stracks) > 1000:
                self._tracker.removed_stracks = self._tracker.removed_stracks[-1000:]

        lost_ids = {int(track.track_id) for track in self._tracker.lost_stracks}
        removed_ids = {int(track.track_id) for track in self._tracker.removed_stracks}
        known_ids = active_ids | lost_ids
        self._prune_objects(known_ids=known_ids, removed_ids=removed_ids)
        return self.objects


def build_tracker(
    tracker_name: str,
    frame_rate: float,
    max_disappeared: int,
    max_distance: float,
    track_high_thresh: float,
    track_low_thresh: float,
    new_track_thresh: float,
    match_thresh: float,
    track_buffer: int,
):
    if tracker_name == "bytetrack":
        return ByteTrackTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            frame_rate=frame_rate,
        )

    return CentroidTracker(
        max_disappeared=max_disappeared,
        max_distance=max_distance,
    )
