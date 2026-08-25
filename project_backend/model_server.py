from typing import Any, Dict

from fastapi import FastAPI, HTTPException


app = FastAPI(title="Deprecated OCR Model Runtime Entrypoint")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "deprecated",
        "message": "Use project_model/main.py for the OCR Model Runtime Service.",
    }


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def deprecated_model_server(path: str) -> Dict[str, Any]:
    raise HTTPException(
        status_code=410,
        detail="project_backend/model_server.py is deprecated. Start project_model/main.py instead.",
    )
