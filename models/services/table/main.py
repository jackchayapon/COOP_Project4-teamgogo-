from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from fastapi import Request
from paddleocr import TableStructureRecognition

from shared.api import IMAGE_REQUEST_OPENAPI, add_readiness_route, create_app, parse_image_request, run_image_inference
from shared.contracts import success_response
from shared.serialization import prediction_list
from shared.settings import device, model_dir

MODEL_NAME = os.getenv("TABLE_MODEL_NAME", "SLANeXt_wired")
SERVICE_NAME = "table-structure-model"
app = create_app("Table Structure Recognition API", MODEL_NAME, service_name=SERVICE_NAME)


@lru_cache(maxsize=1)
def model() -> TableStructureRecognition:
    options: dict[str, Any] = {"model_name": MODEL_NAME, "device": device()}
    if directory := model_dir("TABLE_MODEL_DIR"):
        options["model_dir"] = directory
    return TableStructureRecognition(**options)


@app.post("/api/v1/table-structures", tags=["Model inference"], openapi_extra=IMAGE_REQUEST_OPENAPI)
@app.post("/predict", include_in_schema=False)
async def predict(request: Request) -> dict[str, Any]:
    image = await parse_image_request(request)
    try:
        predictions = run_image_inference(lambda p: prediction_list(model().predict(p)), image.path)
        return success_response(
            request,
            {"predictions": predictions},
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    finally:
        image.cleanup()


add_readiness_route(app, model)
