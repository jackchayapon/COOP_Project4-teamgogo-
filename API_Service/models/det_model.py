from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from paddleocr import TextDetection

from shared.settings import device, model_dir
from shared.serialization import prediction_list


@lru_cache(maxsize=1)
def get_detector() -> TextDetection:
    kwargs: dict[str, Any] = {
        "model_name": os.getenv("DET_MODEL_NAME", "PP-OCRv6_medium_det"),
        "device": device(),
    }
    if directory := model_dir("DET_MODEL_DIR"):
        kwargs["model_dir"] = directory
    return TextDetection(**kwargs)


def predict_detection(image_path: str) -> list[dict[str, Any]]:
    return prediction_list(get_detector().predict(image_path))
