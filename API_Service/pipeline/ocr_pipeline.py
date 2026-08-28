from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from models.det_model import predict_detection
from models.rec_model import predict_recognition


def _value(result: dict[str, Any], key: str) -> Any:
    return result.get(key, result.get("res", {}).get(key))


def _crop_quad(image: np.ndarray, points: Any) -> np.ndarray | None:
    quad = np.asarray(points, dtype=np.float32)
    if quad.shape != (4, 2):
        return None
    width = max(1, int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3]))))
    height = max(1, int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (width, height))


def _text_from_recognition(result: dict[str, Any]) -> tuple[str | None, float | None]:
    texts = _value(result, "rec_texts")
    scores = _value(result, "rec_scores")
    # The standalone module returns singular keys, whereas the OCR pipeline
    # returns plural keys. Accept both result shapes.
    if texts is None:
        texts = _value(result, "rec_text")
    if scores is None:
        scores = _value(result, "rec_score")
    text = texts[0] if isinstance(texts, list) and texts else texts
    score = scores[0] if isinstance(scores, list) and scores else scores
    return text, score


def predict_custom_ocr(image_path: str) -> dict[str, Any]:
    """Detect text first, perspective-crop each polygon, then recognize it.

    This intentionally keeps detection and recognition independent so each model
    can be replaced with a local fine-tuned export without changing the API.
    """
    detections = predict_detection(image_path)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("OpenCV could not decode the uploaded image")

    lines: list[dict[str, Any]] = []
    for detection in detections:
        polygons = _value(detection, "dt_polys") or []
        scores = _value(detection, "dt_scores") or []
        for index, polygon in enumerate(polygons):
            crop = _crop_quad(image, polygon)
            if crop is None or crop.size == 0:
                continue
            # TextRecognition accepts a NumPy BGR image, avoiding temporary crops.
            recognized = predict_recognition(crop)
            text, rec_score = _text_from_recognition(recognized[0]) if recognized else (None, None)
            lines.append(
                {
                    "polygon": polygon,
                    "det_score": scores[index] if index < len(scores) else None,
                    "text": text,
                    "rec_score": rec_score,
                }
            )
    return {"engine": "custom-det-rec", "lines": lines, "detection": detections}
