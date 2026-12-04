"""
Mock prediction module used for UI/UX and integration development while
the real AI model is developed separately.

Every result from this module is clearly marked inference_mode="mock"
and must never be presented to end users as a genuine clinical finding.
"""
import random
import time

MOCK_LABELS = [
    "Research screening estimate: No Dementia Signal Detected",
    "Research screening estimate: Dementia-Associated Signal Detected",
]


def predict_audio_mock(audio_path: str) -> dict:
    """Simulates an inference call. Returns a structured dict matching
    the shared contract described in docs/api-contract.md."""
    start = time.time()

    # Simulated "processing" — replace with real inference timing once
    # the actual model is integrated.
    time.sleep(0.3)

    raw_probability = round(random.uniform(0.1, 0.9), 4)
    prediction = MOCK_LABELS[1] if raw_probability >= 0.5 else MOCK_LABELS[0]

    processing_time = round(time.time() - start, 3)

    return {
        "prediction": prediction,
        "raw_probability": raw_probability,
        # No calibration has actually been applied to this mock output,
        # so calibrated_probability and calibration_method stay unset.
        "calibrated_probability": None,
        "calibration_method": None,
        "model_name": "DementiaNet Demo Model",
        "model_version": "0.1.0-demo",
        "inference_mode": "mock",
        "status": "completed",
        "processing_time": processing_time,
        "disclaimer": "Demonstration output only. Not a clinical diagnosis.",
    }
