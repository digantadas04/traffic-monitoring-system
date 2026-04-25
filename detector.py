from __future__ import annotations

import math
from typing import List, Optional

from constants import COCO_VEHICLE_CLASSES, TRACK_CLASS_MAP, TRACK_CLASS_NAMES
from deps import YOLO, np, torch
from models import Detection
from thresholds import effective_detection_conf_threshold, effective_min_box_area
from utils import (
    bbox_area,
    crop_motorcycle_search_area,
    euclidean_distance,
    intersection_area,
    point_in_polygon,
    compute_iou,
)


def load_model(model_path: str) -> YOLO:
    try:
        model = YOLO(model_path)
        try:
            model.fuse()
        except Exception:
            pass
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load YOLO model '{model_path}'. "
            "If this is the first run, download may be required."
        ) from exc


def resolve_device(device_name: str) -> str:
    if device_name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        return "cpu"
    return device_name


def detect_vehicles(
    model: YOLO,
    frame: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    device: str,
    min_box_area: int,
    dedupe_iou: float,
    roi_polygon: Optional[np.ndarray],
    motorcycle_imgsz: int,
    motorcycle_conf: float,
    run_motorcycle_pass: bool,
    tracking_conf_threshold: Optional[float] = None,
) -> List[Detection]:
    detections: List[Detection] = []
    predict_conf_threshold = min(conf_threshold, effective_detection_conf_threshold(3, conf_threshold))
    if tracking_conf_threshold is not None:
        predict_conf_threshold = min(predict_conf_threshold, tracking_conf_threshold)
    frame_height, frame_width = frame.shape[:2]

    def collect_detections(
        results_object,
        pass_conf_threshold: float,
        class_ids: Optional[set[int]] = None,
        x_offset: int = 0,
        y_offset: int = 0,
    ) -> None:
        if results_object.boxes is None:
            return

        for box in results_object.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 += x_offset
            x2 += x_offset
            y1 += y_offset
            y2 += y_offset
            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(0, min(x2, frame_width - 1))
            y2 = max(0, min(y2, frame_height - 1))

            class_id = int(box.cls[0].item())
            if class_id not in COCO_VEHICLE_CLASSES:
                continue
            if class_ids is not None and class_id not in class_ids:
                continue

            canonical_class_id = TRACK_CLASS_MAP[class_id]
            confidence = float(box.conf[0].item())
            required_conf = (
                min(effective_detection_conf_threshold(canonical_class_id, conf_threshold), pass_conf_threshold)
                if canonical_class_id == 3
                else effective_detection_conf_threshold(canonical_class_id, conf_threshold)
            )
            if tracking_conf_threshold is not None:
                required_conf = min(required_conf, tracking_conf_threshold)
            if confidence < required_conf:
                continue
            if bbox_area((x1, y1, x2, y2)) < effective_min_box_area(canonical_class_id, min_box_area):
                continue

            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
            anchor = ((x1 + x2) // 2, y2)
            if roi_polygon is not None and not point_in_polygon(anchor, roi_polygon):
                continue

            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    centroid=centroid,
                    anchor=anchor,
                    confidence=confidence,
                    class_id=canonical_class_id,
                    class_name=TRACK_CLASS_NAMES[canonical_class_id],
                )
            )

    results = model.predict(
        source=frame,
        conf=predict_conf_threshold,
        iou=iou_threshold,
        imgsz=imgsz,
        classes=list(COCO_VEHICLE_CLASSES.keys()),
        agnostic_nms=False,
        device=device,
        verbose=False,
    )[0]
    collect_detections(results, pass_conf_threshold=conf_threshold)

    if motorcycle_imgsz > 0 and run_motorcycle_pass:
        motorcycle_frame, x_offset, y_offset = crop_motorcycle_search_area(frame, roi_polygon)
        motorcycle_predict_conf = motorcycle_conf
        if tracking_conf_threshold is not None:
            motorcycle_predict_conf = min(motorcycle_predict_conf, tracking_conf_threshold)
        motorcycle_results = model.predict(
            source=motorcycle_frame,
            conf=max(0.05, min(motorcycle_predict_conf, 0.25)),
            iou=iou_threshold,
            imgsz=max(imgsz, motorcycle_imgsz),
            classes=[3],
            agnostic_nms=False,
            device=device,
            verbose=False,
        )[0]
        collect_detections(
            motorcycle_results,
            pass_conf_threshold=motorcycle_conf,
            class_ids={3},
            x_offset=x_offset,
            y_offset=y_offset,
        )

    return deduplicate_detections(detections, dedupe_iou)


def deduplicate_detections(detections: List[Detection], dedupe_iou: float) -> List[Detection]:
    if len(detections) < 2:
        return detections

    filtered: List[Detection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        is_duplicate = False
        for kept in filtered:
            if are_duplicate_detections(detection, kept, dedupe_iou):
                is_duplicate = True
                break

        if not is_duplicate:
            filtered.append(detection)

    return filtered


def are_duplicate_detections(
    first: Detection,
    second: Detection,
    dedupe_iou: float,
) -> bool:
    iou = compute_iou(first.bbox, second.bbox)
    smaller_area = min(bbox_area(first.bbox), bbox_area(second.bbox))
    if smaller_area <= 0:
        return False

    overlap_area = intersection_area(first.bbox, second.bbox)
    overlap_ratio = overlap_area / smaller_area
    center_distance = euclidean_distance(first.centroid, second.centroid)
    size_scale = math.sqrt(smaller_area)

    if first.class_id != second.class_id:
        if 3 in {first.class_id, second.class_id}:
            return (
                iou >= 0.90
                and overlap_ratio >= 0.95
                and center_distance <= max(10.0, size_scale * 0.20)
            )

        return (
            iou >= max(dedupe_iou, 0.70)
            and overlap_ratio >= 0.88
            and center_distance <= max(14.0, size_scale * 0.25)
        )

    if iou >= dedupe_iou:
        return True

    return overlap_ratio >= 0.80 and center_distance <= max(18.0, size_scale * 0.35)
