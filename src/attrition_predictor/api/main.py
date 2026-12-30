"""FastAPI service exposing attrition risk scoring, batch scoring, and model metadata."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from attrition_predictor import __version__
from attrition_predictor.api.schemas import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    EmployeeProfile,
    PredictionResponse,
)
from attrition_predictor.models.predict import AttritionPredictor


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the serialized ML pipeline once on startup."""
    try:
        application.state.predictor = AttritionPredictor.from_artifact()
    except FileNotFoundError:
        application.state.predictor = None
    yield


app = FastAPI(
    title="Employee Attrition Predictor API",
    description=(
        "Production REST API for predicting employee attrition risk using a leak-free "
        "ML pipeline and SHAP local explanations."
    ),
    version=__version__,
    lifespan=lifespan,
)


def _get_predictor(application: FastAPI) -> AttritionPredictor:
    predictor: AttritionPredictor | None = getattr(application.state, "predictor", None)
    if predictor is None:
        try:
            predictor = AttritionPredictor.from_artifact()
            application.state.predictor = predictor
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Model artifact not loaded. Run 'attrition train' before serving.",
            ) from exc
    return predictor


@app.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Return service status and whether the trained model bundle is loaded."""
    predictor: AttritionPredictor | None = getattr(app.state, "predictor", None)
    return {
        "status": "healthy" if predictor is not None else "degraded",
        "model_loaded": predictor is not None,
        "version": __version__,
    }


@app.get("/model-info", tags=["Metadata"])
def model_info() -> dict[str, Any]:
    """Return training benchmark metrics, operating threshold, and artifact metadata."""
    predictor = _get_predictor(app)
    return predictor.metadata


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_employee(
    profile: EmployeeProfile,
    top_n: int = Query(default=5, ge=1, le=20),
) -> PredictionResponse:
    """Predict attrition risk and return top-N SHAP drivers for a single employee."""
    predictor = _get_predictor(app)
    result = predictor.predict_one(profile.model_dump(), top_n=top_n)
    return PredictionResponse(
        attrition_probability=result["attrition_probability"],
        attrition_risk_percent=result["attrition_risk_percent"],
        risk_tier=result["risk_tier"],
        predicted_attrition=result["predicted_attrition"],
        operating_threshold=result["operating_threshold"],
        top_factors=result["top_factors"],
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score up to 500 employee profiles in a single vectorized batch request."""
    predictor = _get_predictor(app)
    df_in = pd.DataFrame([emp.model_dump() for emp in payload.employees])
    scored = predictor.predict_batch(df_in)

    items = [
        BatchPredictionItem(
            index=int(idx),
            attrition_probability=float(row["attrition_probability"]),
            attrition_risk_percent=float(row["attrition_risk_percent"]),
            risk_tier=str(row["risk_tier"]),  # type: ignore[arg-type]
            predicted_attrition=str(row["predicted_attrition"]),  # type: ignore[arg-type]
        )
        for idx, row in scored.iterrows()
    ]
    return BatchPredictionResponse(
        count=len(items),
        operating_threshold=predictor.operating_threshold,
        predictions=items,
    )
