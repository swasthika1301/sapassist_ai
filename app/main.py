"""SAPAssist AI FastAPI application."""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException

from app.schemas import BatchPredictionRequest, PredictionRequest, PredictionResponse
from app.services.model_service import model_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sapassist-api")

app = FastAPI(
    title="SAPAssist AI",
    description="Domain-specialized SAP support ticket analysis",
    version="1.0.0",
)


@app.on_event("startup")
def startup() -> None:
    model_service.startup()
    if model_service.available:
        logger.info("SAPAssist model loaded once at startup")
    else:
        logger.warning("SAPAssist model unavailable: %s", model_service.load_error)


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy" if model_service.available else "degraded",
        "model_available": model_service.available,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        return PredictionResponse(**model_service.predict(request.ticket_description))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=502, detail=f"Invalid model output: {exc}") from exc


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResponse]:
    responses: list[PredictionResponse] = []
    for ticket in request.tickets:
        if not ticket.strip():
            raise HTTPException(status_code=422, detail="Batch tickets must not be empty")
        try:
            responses.append(PredictionResponse(**model_service.predict(ticket)))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=502, detail=f"Invalid model output: {exc}") from exc
    return responses


@app.get("/metadata")
def metadata() -> dict:
    return {
        "project": "SAPAssist AI",
        "model_id": model_service.engine.model_id,
        "supported_modules": ["SAP MM", "SAP SD", "SAP FI", "SAP HCM", "SAP EWM"],
        "supported_priorities": ["Low", "Medium", "High", "Critical"],
        "deployment": os.getenv("SAPASSIST_DEPLOYMENT", "local"),
    }
