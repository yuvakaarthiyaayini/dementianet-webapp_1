"""
Real DementiaNet research inference integration.

The supplied model bundles contain estimators and feature columns, but no
probability calibrator. Therefore this service returns model class labels and
decision scores only; it never presents a decision score as a probability.
"""
import os
import time
from pathlib import Path
from functools import lru_cache

from app.config import settings

DISCLAIMER = (
    "Experimental research output only. Not a clinical diagnosis, "
    "not a clinical probability, and not for treatment decisions."
)

@lru_cache(maxsize=1)
def _engine():
    from audio_inference import DementiaNetAudioInference
    backend_root = Path(__file__).resolve().parents[2]
    artifact_root = Path(os.getenv("MODEL_ARTIFACT_ROOT", str(backend_root / "models")))
    runtime_path = Path(os.getenv(
        "DEMENTIANET_RUNTIME_PATH", str(backend_root / "dementianet_feature_runtime.py")
    ))
    cache_dir = Path(os.getenv("HF_CACHE_DIR", str(backend_root / "model_cache")))
    return DementiaNetAudioInference(
        artifact_root=artifact_root,
        runtime_path=runtime_path,
        hf_cache_dir=cache_dir,
    )

def predict_audio(audio_path: str) -> dict:
    started = time.perf_counter()
    result = _engine().predict_audio(audio_path)
    models = result.get("models", {})
    readable = []
    for model_id, item in models.items():
        readable.append(f"{model_id}: {item.get('predicted_class_name', 'Unavailable')}")
    disagreement = result.get("candidate_models_disagree", False)
    summary = " | ".join(readable)
    if disagreement:
        summary += " | Candidate models disagree"
    return {
        "prediction": summary or "No model output available",
        "raw_probability": None,
        "calibrated_probability": None,
        "calibration_method": None,
        "model_name": "DementiaNet research candidate models (2-model comparison)",
        "model_version": "research-bundles-2026-12-03",
        "inference_mode": "real",
        "status": "completed",
        "processing_time": time.perf_counter() - started,
        "disclaimer": DISCLAIMER,
        "model_outputs": models,
        "candidate_models_disagree": disagreement,
        "metadata": result.get("metadata", {}),
    }
