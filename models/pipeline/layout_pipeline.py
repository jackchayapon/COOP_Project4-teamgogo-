from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shared.contracts import ModelAPIError
from shared.upstream import post_images


def _payload(value: dict[str, Any]) -> dict[str, Any]:
    nested = value.get("res")
    return nested if isinstance(nested, dict) else value


def _bbox_from_points(points: Any) -> list[float] | None:
    array = np.asarray(points, dtype=float)
    if array.shape == (4,):
        x1, y1, x2, y2 = array.tolist()
    elif array.ndim == 2 and array.shape[1] == 2:
        x1, y1 = array.min(axis=0).tolist()
        x2, y2 = array.max(axis=0).tolist()
    else:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def _region(
    bbox: list[float],
    *,
    label: str,
    score: float | None,
    source: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(width), x1))
    x2 = max(0.0, min(float(width), x2))
    y1 = max(0.0, min(float(height), y1))
    y2 = max(0.0, min(float(height), y2))
    return {
        "label": label,
        "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "bbox_ratio": [
            round(x1 / width, 6),
            round(y1 / height, 6),
            round(x2 / width, 6),
            round(y2 / height, 6),
        ],
        "score": score,
        "source": source,
    }


def _layout_regions(predictions: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for prediction in predictions:
        value = _payload(prediction)
        boxes = value.get("boxes") or value.get("layout_boxes") or []
        for box in boxes:
            if not isinstance(box, dict):
                continue
            bbox = _bbox_from_points(
                box.get("coordinate") or box.get("bbox") or box.get("box") or box.get("points")
            )
            if bbox is None:
                continue
            raw_score = box.get("score", box.get("confidence"))
            score = float(raw_score) if raw_score is not None else None
            regions.append(
                _region(
                    bbox,
                    label=str(box.get("label") or box.get("category") or "layout"),
                    score=score,
                    source="layout",
                    width=width,
                    height=height,
                )
            )
    return regions


def _text_regions(
    predictions: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    expand: bool,
    padding: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    top, right, bottom, left = padding
    for prediction in predictions:
        value = _payload(prediction)
        polygons = value.get("dt_polys") or value.get("polygons") or []
        scores = value.get("dt_scores") or value.get("scores") or []
        for index, polygon in enumerate(polygons):
            bbox = _bbox_from_points(polygon)
            if bbox is None:
                continue
            if expand:
                bbox = [bbox[0] - left, bbox[1] - top, bbox[2] + right, bbox[3] + bottom]
            score = float(scores[index]) if index < len(scores) else None
            regions.append(
                _region(
                    bbox,
                    label="text",
                    score=score,
                    source="text-detection",
                    width=width,
                    height=height,
                )
            )
    return regions


def _contains(outer: list[float], inner: list[float], tolerance: float = 2.0) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def analyze_document_layout(
    image_path: Path,
    *,
    layout_url: str,
    detector_url: str,
    request_id: str,
    expand_text_rois: bool,
    auto_roi_mode: str,
    padding: tuple[int, int, int, int],
) -> dict[str, Any]:
    if auto_roi_mode not in {"text-line", "layout", "hybrid"}:
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            "auto_roi_mode must be text-line, layout, or hybrid.",
            details=[{"field": "auto_roi_mode", "received": auto_roi_mode}],
        )
    image = cv2.imread(str(image_path))
    if image is None:
        raise ModelAPIError(422, "INVALID_IMAGE", "OpenCV could not decode the image.")
    height, width = image.shape[:2]

    layout_data = post_images(
        layout_url,
        "/api/v1/layout-predictions",
        [image_path],
        request_id=request_id,
    )
    detection_data = post_images(
        detector_url,
        "/api/v1/text-detections",
        [image_path],
        request_id=request_id,
    )
    layouts = _layout_regions(layout_data.get("predictions") or [], width, height)
    texts = _text_regions(
        detection_data.get("predictions") or [],
        width,
        height,
        expand=expand_text_rois,
        padding=padding,
    )

    structural = [region for region in layouts if region["label"].lower() in {"table", "image", "figure"}]
    filtered_texts = [
        text
        for text in texts
        if not any(
            region["label"].lower() == "table" and _contains(region["bbox"], text["bbox"])
            for region in structural
        )
    ]
    filtered_structural = [
        region
        for region in structural
        if region["label"].lower() == "table"
        or not any(_contains(region["bbox"], text["bbox"]) for text in texts)
    ]

    if auto_roi_mode == "layout":
        regions = layouts
    elif auto_roi_mode == "text-line":
        regions = [*filtered_texts, *filtered_structural]
    else:
        regions = [*layouts, *filtered_texts]
    regions.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return {
        "image": {"width": width, "height": height},
        "mode": auto_roi_mode,
        "expand_text_rois": expand_text_rois,
        "regions": regions,
        "counts": {
            "layout": len(layouts),
            "text": len(texts),
            "returned": len(regions),
        },
        "raw": {
            "layout": layout_data.get("predictions") or [],
            "detection": detection_data.get("predictions") or [],
        },
    }
