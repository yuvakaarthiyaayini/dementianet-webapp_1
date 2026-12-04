"""
Pydantic schemas for API request/response validation. These define the
public API contract — see docs/api-contract.md for the full description
consumed by the frontend and by the future AI integration.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class AssessmentResponse(BaseModel):
    id: str
    created_at: datetime
    filename: str
    audio_format: Optional[str] = None
    duration: Optional[float] = None
    status: str

    prediction: Optional[str] = None
    raw_probability: Optional[float] = None
    calibrated_probability: Optional[float] = None
    calibration_method: Optional[str] = None

    model_name: Optional[str] = None
    model_version: Optional[str] = None
    inference_mode: Optional[str] = None

    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    disclaimer: str = Field(
        default="Experimental research output. Not a clinical diagnosis."
    )

    class Config:
        from_attributes = True


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_status: str  # "mock" | "active" | "unavailable"
    supported_audio_formats: list[str]
    inference_available: bool


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str


class ReportMetaResponse(BaseModel):
    assessment_id: str
    report_ready: bool
    download_url: str
