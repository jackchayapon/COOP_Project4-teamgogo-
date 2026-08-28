from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from paddleocr import TextRecognition

from shared.settings import device, model_dir
from shared.serialization import prediction_list


@lru_cache(maxsize=1)
def get_recognizer() -> TextRecognition:
    kwargs: dict[str, Any] = {
        "model_name": os.getenv("REC_MODEL_NAME", "th_PP-OCRv5_mobile_rec"),
        "device": device(),
    }
    if directory := model_dir("REC_MODEL_DIR"):
        kwargs["model_dir"] = directory
    return TextRecognition(**kwargs)


def predict_recognition(image_path: str) -> list[dict[str, Any]]:
    return prediction_list(get_recognizer().predict(image_path))


def predict_recognition_batch(image_paths: list[str]) -> list[dict[str, Any]]:
    batch_size = max(1, min(len(image_paths), int(os.getenv("REC_BATCH_SIZE", "8"))))
    return prediction_list(get_recognizer().predict(input=image_paths, batch_size=batch_size))
