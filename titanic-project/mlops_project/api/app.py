"""FastAPI application for model inference."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from api.middleware import observability_middleware
from api.schemas import EvaluateResponse, PredictRequest, PredictResponse, TrainResponse
from pipelines.prediction_pipeline import run_prediction_pipeline
from pipelines.training_pipeline import run_training_pipeline
from src.evaluate import evaluate_latest


app = FastAPI(title="Titanic Survival Prediction API")
app.middleware("http")(observability_middleware)


@app.get("/")
def health_check():
    # Simple health check endpoint
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    # Predict survival based on passenger features
    try:
        payload = [item.model_dump() for item in request.passengers]
        result = run_prediction_pipeline(payload)
        return PredictResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/train", response_model=TrainResponse)
def train_model():
    # Trigger a training run and return the model artifact reference
    try:
        model_path = run_training_pipeline()
        return TrainResponse(model_version=model_path.name, model_path=str(model_path))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate_model():
    # Evaluate the latest model on its associated dataset
    try:
        result = evaluate_latest()
        return EvaluateResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
