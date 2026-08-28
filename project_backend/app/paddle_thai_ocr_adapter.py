import logging
from typing import Any, Dict, List

import numpy as np

from .model_runtime_client import (
    ModelRuntimeUnavailableError,
    is_model_runtime_configured,
    model_runtime_configuration_error,
    remote_recognize_image,
    remote_recognize_images,
)


class PaddleThaiOcrUnavailableError(RuntimeError):
    pass


logger = logging.getLogger(__name__)

PADDLE_THAI_OCR_MODEL_NAME = "th_PP-OCRv5_mobile_rec"


def run_paddle_thai_ocr(opencv_img: np.ndarray) -> Dict[str, Any]:
    if opencv_img is None or opencv_img.size == 0:
        return {
            "text": "",
            "confidence": 0.0,
            "engine": "paddle_thai_ocr",
            "model": PADDLE_THAI_OCR_MODEL_NAME,
            "error": "empty_image",
        }

    logger.info("Using remote OCR runtime")
    if not is_model_runtime_configured():
        raise PaddleThaiOcrUnavailableError(model_runtime_configuration_error())
    try:
        remote_result = remote_recognize_image(opencv_img)
    except ModelRuntimeUnavailableError as error:
        raise PaddleThaiOcrUnavailableError(str(error)) from error
    except Exception as error:
        raise PaddleThaiOcrUnavailableError(str(error)) from error

    if remote_result is None:
        raise PaddleThaiOcrUnavailableError("Remote OCR runtime returned no result.")
    if not isinstance(remote_result, dict):
        raise PaddleThaiOcrUnavailableError("Remote OCR runtime returned an invalid response.")
    return remote_result


def run_paddle_thai_ocr_batch(opencv_images: List[np.ndarray]) -> List[Dict[str, Any]]:
    if not opencv_images:
        return []

    logger.info("Using remote OCR runtime")
    if not is_model_runtime_configured():
        raise PaddleThaiOcrUnavailableError(model_runtime_configuration_error())
    try:
        remote_result = remote_recognize_images(opencv_images)
    except ModelRuntimeUnavailableError as error:
        raise PaddleThaiOcrUnavailableError(str(error)) from error
    except Exception as error:
        raise PaddleThaiOcrUnavailableError(str(error)) from error

    if remote_result is None:
        raise PaddleThaiOcrUnavailableError("Remote OCR runtime returned no result.")
    if not isinstance(remote_result, dict):
        raise PaddleThaiOcrUnavailableError("Remote OCR runtime returned an invalid response.")
    results = remote_result.get("results")
    if not isinstance(results, list):
        raise PaddleThaiOcrUnavailableError("Remote OCR runtime returned an invalid batch response.")
    return [item if isinstance(item, dict) else {"text": "", "confidence": 0.0, "error": "invalid_batch_item"} for item in results]
