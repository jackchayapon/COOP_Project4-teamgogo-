from __future__ import annotations

import os

from fastapi import File, UploadFile

from models.det_model import predict_detection
from shared.api import create_app, remove_file, run_image_inference, save_upload

MODEL_NAME = os.getenv("DET_MODEL_NAME", "PP-OCRv6_medium_det")
app = create_app("Text Detection API", MODEL_NAME)


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    path = await save_upload(image)
    try:
        return {"model": MODEL_NAME, "predictions": run_image_inference(predict_detection, path)}
    finally:
        remove_file(path)
