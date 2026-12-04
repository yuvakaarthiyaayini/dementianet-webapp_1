"""
SQLAlchemy model for a single assessment record.

Intentionally minimal: no personal information is stored, only what is
needed to process and report on a single audio-based research assessment.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, DateTime, Integer

from app.database import Base


def generate_assessment_id() -> str:
    return f"DN-{uuid.uuid4().hex[:10].upper()}"


class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(String, primary_key=True, default=generate_assessment_id)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    filename = Column(String, nullable=False)
    audio_format = Column(String, nullable=True)
    duration = Column(Float, nullable=True)

    status = Column(String, default="received")  # received, processing, completed, error

    prediction = Column(String, nullable=True)
    raw_probability = Column(Float, nullable=True)
    calibrated_probability = Column(Float, nullable=True)
    calibration_method = Column(String, nullable=True)

    model_name = Column(String, nullable=True)
    model_version = Column(String, nullable=True)
    inference_mode = Column(String, nullable=True)  # "mock" or "real"

    processing_time = Column(Float, nullable=True)
    error_message = Column(String, nullable=True)
