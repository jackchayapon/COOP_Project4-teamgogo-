from __future__ import annotations

import os

from fastapi import Request

from models.rec_model import get_recognizer, predict_recognition, predict_recognition_batch
from shared.api import BATCH_IMAGE_REQUEST_OPENAPI, IMAGE_REQUEST_OPENAPI, add_readiness_route, create_app, parse_image_request, run_image_inference
from shared.contracts import success_response

MODEL_NAME = os.getenv("REC_MODEL_NAME", "th_PP-OCRv5_mobile_rec")
SERVICE_NAME = "thai-text-recognition-model"
app = create_app("Thai Text Recognition API", MODEL_NAME, service_name=SERVICE_NAME)


@app.post("/api/v1/text-recognitions", tags=["Model inference"], openapi_extra=IMAGE_REQUEST_OPENAPI)
@app.post("/predict", include_in_schema=False)
async def predict(request: Request) -> dict:
    image = await parse_image_request(request)
    try:
        predictions = run_image_inference(predict_recognition, image.path)
        return success_response(
            request,
            {"predictions": predictions},
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    finally:
        image.cleanup()


@app.post("/api/v1/text-recognition-batches", tags=["Model inference"], openapi_extra=BATCH_IMAGE_REQUEST_OPENAPI)
async def recognize_batch(request: Request) -> dict:
    images = await parse_image_request(request, multiple=True)
    try:
        predictions = predict_recognition_batch([str(path) for path in images.paths])
        return success_response(
            request,
            {"predictions": predictions, "count": len(predictions)},
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    finally:
        images.cleanup()


add_readiness_route(app, get_recognizer)
