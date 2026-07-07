"""Pydantic request/response models for the AG News API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="News headline / article text")

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "NASA launches new telescope to study distant galaxies"}]
        }
    }


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200, description="List of news texts")


class PredictResponse(BaseModel):
    text: str
    class_index: int
    category: str
    confidence: float
    probabilities: dict[str, float]


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    name: str
    task: str
    classes: dict[str, str]
    features: str
    classifier: str
    dataset: str
    test_accuracy: float
