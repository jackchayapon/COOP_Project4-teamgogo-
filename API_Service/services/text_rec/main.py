from __future__ import annotations

import os

from fastapi import File, UploadFile

from models.rec_model import predict_recognition
from shared.api import create_app, remove_file, run_image_inference, save_upload

MODEL_NAME = os.getenv("REC_MODEL_NAME", "th_PP-OCRv5_mobile_rec")
app = create_app("Thai Text Recognition API", MODEL_NAME)


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    path = await save_upload(image)
    try:
        return {"model": MODEL_NAME, "predictions": run_image_inference(predict_recognition, path)}
    finally:
        remove_file(path)
