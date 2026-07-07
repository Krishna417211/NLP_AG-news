"""FastAPI service for AG News topic classification.

Run:  uvicorn app.main:app --reload   then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException

from agnews.model import ARTIFACT_PATH, get_model

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

INFO_PATH = ARTIFACT_PATH.parent / "model_info.json"

app = FastAPI(
    title="AG News Topic Classifier API",
    description=(
        "Classifies news text into World / Sports / Business / Sci-Tech. "
        "Converted from AG_news.ipynb (TF-IDF preprocessing) with an added "
        "LogisticRegression classifier."
    ),
    version="1.0.0",
)


def _to_response(pred) -> PredictResponse:
    return PredictResponse(
        text=pred.text,
        class_index=pred.class_index,
        category=pred.category,
        confidence=round(pred.confidence, 4),
        probabilities={k: round(v, 4) for k, v in pred.probabilities.items()},
    )


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=ARTIFACT_PATH.exists())


@app.get("/model/info", response_model=ModelInfoResponse, tags=["ops"])
def model_info() -> ModelInfoResponse:
    if not INFO_PATH.exists():
        raise HTTPException(status_code=503, detail="model_info.json missing; run `python -m agnews.train`")
    info = json.loads(Path(INFO_PATH).read_text())
    return ModelInfoResponse(
        name=info["name"],
        task=info["task"],
        classes={str(k): v for k, v in info["classes"].items()},
        features=info["features"],
        classifier=info["classifier"],
        dataset=info["dataset"],
        test_accuracy=info["test_accuracy"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest) -> PredictResponse:
    return _to_response(get_model().predict(req.text))


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    preds = get_model().predict_many(req.texts)
    return BatchPredictResponse(results=[_to_response(p) for p in preds])


@app.get("/", include_in_schema=False)
def root():
    return {"service": "AG News Topic Classifier API", "docs": "/docs"}
