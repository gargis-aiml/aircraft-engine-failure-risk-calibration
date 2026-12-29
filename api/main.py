"""
FastAPI application exposing the C-MAPSS engine failure-risk inference module.

Run from the project root:
    uvicorn api.main:app --reload

POST /predict with chronological raw engine-cycle records. Each record must
contain engine_id, cycle, setting_1..3 and sensor_1..21.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.predict import predict_engine_failure_risk

LOGGER = logging.getLogger(__name__)

app = FastAPI(
    title="Aircraft Engine Failure Risk API",
    description=(
        "Research API for predicting whether a C-MAPSS engine is within "
        "30 cycles of its labelled failure point."
    ),
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    """A chronological history of raw observations for one engine."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=6,
        description=(
            "At least six chronological engine-cycle records. Each record "
            "requires engine_id, cycle, setting_1..3 and sensor_1..21."
        ),
    )
    threshold: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Optional classification threshold; defaults to model metadata.",
    )


@app.get("/")
def root() -> dict[str, str]:
    """Basic service information."""
    return {
        "service": "Aircraft Engine Failure Risk API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check; does not load or validate model artefacts."""
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    """Return calibrated failure risk for the latest record in one engine history."""
    try:
        return predict_engine_failure_risk(
            request.records,
            threshold=request.threshold,
        )
    except FileNotFoundError as exc:
        LOGGER.exception("Prediction artefact unavailable.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Unexpected prediction failure.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        ) from exc
