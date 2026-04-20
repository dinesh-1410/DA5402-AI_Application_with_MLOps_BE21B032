"""Pydantic request/response models (matches LLD table)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw ticket text") # Raw ticket text (required, minimum length is 1)


class PredictResponse(BaseModel):
    label: str # Label of the prediction
    confidence: float # Confidence of the prediction
    model_version: str # Model version of the prediction
    request_id: str # Request ID of the prediction


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1) # Request ID of the feedback (required, minimum length is 1)
    true_label: str = Field(..., min_length=1) # True label of the feedback (required, minimum length is 1)
    ticket_text: str | None = Field(
        default=None,
        description="Optional raw text stored encrypted at rest for audit",
    )


class FeedbackResponse(BaseModel):
    status: str # Feedback status of the API
    error_rate: float | None = None # Error rate of the API (optional, default is None)


class HealthResponse(BaseModel):
    status: str # Health status of the API


class ReadyResponse(BaseModel):
    status: str # Ready status of the API
    detail: str | None = None # Detail of the API (optional, default is None)
