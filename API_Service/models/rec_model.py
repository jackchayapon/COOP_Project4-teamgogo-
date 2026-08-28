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
