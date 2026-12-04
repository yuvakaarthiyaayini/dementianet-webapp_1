"""
Stable integration point between the API and the prediction backend.

IMPORTANT FOR THE AI RESEARCHER:
Replace the body of `predict_audio` to call your real inference
pipeline instead of `predict_audio_mock`. Keep the function signature
and the shape of the returned dict unchanged (see docs/api-contract.md)
so the API routes and frontend require no changes.

    def predict_audio(audio_path: str) -> dict:
        ...
        return {
            "prediction": str,
            "raw_probability": float | None,
            "calibrated_probability": float | None,
            "calibration_method": str | None,
            "model_name": str,
            "model_version": str,
            "inference_mode": "real",
            "status": "completed" | "error",
            "processing_time": float,
            "disclaimer": str,
        }
"""
from app.services.mock_predictor import predict_audio_mock


def predict_audio(audio_path: str) -> dict:
    # --- Mock implementation (current) ---
    return predict_audio_mock(audio_path)

    # --- Real implementation (future) ---
    # from my_model_package import run_inference
    # return run_inference(audio_path)
