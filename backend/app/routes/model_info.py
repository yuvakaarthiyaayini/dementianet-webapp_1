from fastapi import APIRouter
from app.config import settings
from app.schemas.assessment import ModelInfoResponse

router = APIRouter(tags=["model"])


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    return ModelInfoResponse(
        model_name=settings.model_name,
        model_version=settings.model_version,
        model_status="mock" if settings.mock_mode else "active",
        supported_audio_formats=list(settings.allowed_audio_extensions),
        inference_available=True,
    )
