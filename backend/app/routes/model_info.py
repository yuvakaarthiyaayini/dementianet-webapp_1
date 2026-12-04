from pathlib import Path
from fastapi import APIRouter
from app.config import settings
from app.schemas.assessment import ModelInfoResponse

router = APIRouter(tags=["model"])

@router.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    backend_root = Path(__file__).resolve().parents[2]
    required = [
        backend_root / "models" / "SGD_WavLM_MEAN_ACOUSTIC" / "model_pipeline.joblib",
        backend_root / "models" / "LINEARSVC_WAVLM_STD_ACOUSTIC_PARALINGUISTIC" / "model_pipeline.joblib",
        backend_root / "dementianet_feature_runtime.py",
    ]
    available = all(p.exists() for p in required)
    return ModelInfoResponse(
        model_name=settings.model_name,
        model_version=settings.model_version,
        model_status="active" if available else "unavailable",
        supported_audio_formats=list(settings.allowed_audio_extensions),
        inference_available=available,
    )
