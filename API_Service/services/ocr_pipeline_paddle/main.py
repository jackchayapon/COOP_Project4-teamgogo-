from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from fastapi import File, UploadFile
from paddleocr import PaddleOCR

from shared.api import create_app, remove_file, run_image_inference, save_upload
from shared.serialization import prediction_list
from shared.settings import device, model_dir

DET_MODEL = os.getenv("DET_MODEL_NAME", "PP-OCRv6_medium_det")
REC_MODEL = os.getenv("REC_MODEL_NAME", "th_PP-OCRv5_mobile_rec")
app = create_app("PaddleOCR Thai OCR Pipeline API", f"{DET_MODEL} + {REC_MODEL}")


@lru_cache(maxsize=1)
def model() -> PaddleOCR:
    # This is the requested PaddleOCR pipeline; model directories are optional so
    # a deployment can use either local custom weights or official model names.
    options: dict[str, Any] = {
        "text_detection_model_name": DET_MODEL,
        "text_recognition_model_name": REC_MODEL,
        "use_doc_orientation_classify": False,
        "text_det_unclip_ratio": 2,
        "text_det_thresh": 0.25,
        "text_det_box_thresh": 0.6,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "enable_mkldnn": False,
        "device": device(),
    }
    if directory := model_dir("DET_MODEL_DIR"):
        options["text_detection_model_dir"] = directory
    if directory := model_dir("REC_MODEL_DIR"):
        options["text_recognition_model_dir"] = directory
    return PaddleOCR(**options)


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, Any]:
    path = await save_upload(image)
    try:
        predictions = run_image_inference(lambda p: prediction_list(model().predict(p)), path)
        return {"engine": "PaddleOCR", "det_model": DET_MODEL, "rec_model": REC_MODEL, "predictions": predictions}
    finally:
        remove_file(path)
