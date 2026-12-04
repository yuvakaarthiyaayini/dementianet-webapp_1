# DementiaNet — API Contract for AI Model Integration

This document describes the exact contract between the DementiaNet backend
and the inference pipeline, so the AI researcher can plug in a real model
without any frontend or API route changes.

## Integration point

All inference calls go through a single function:

```python
# backend/app/services/inference_service.py

def predict_audio(audio_path: str) -> dict:
    ...
```

- **Input:** `audio_path` — absolute path to a temporarily stored audio file
  (`.wav`, `.mp3`, or `.flac`). The backend deletes this file immediately
  after `predict_audio` returns, so do not rely on it existing afterward.
- **Output:** a `dict` with the fields below. The backend does not care
  about the internal architecture of the model — only this return shape.

Currently `predict_audio` delegates to `services/mock_predictor.py`. To
integrate a real model, replace the body of `predict_audio` with a call
into your pipeline, keeping the return shape identical.

## Pipeline flow

```
Audio file
    ↓
Audio validation      (app/services/audio_validator.py)
    ↓
Temporary audio storage (app/utils/file_handler.py)
    ↓
Inference service      (app/services/inference_service.py)
    ↓
Actual AI model         ← you implement this part
    ↓
Prediction and calibration
    ↓
Structured API response (app/schemas/assessment.py)
    ↓
Frontend results dashboard
```

## Return dictionary fields

| Field                    | Type            | Required | Notes |
|---------------------------|-----------------|----------|-------|
| `prediction`              | `str`           | yes      | Human-readable research label, e.g. `"Research screening estimate: No Dementia Signal Detected"`. |
| `raw_probability`          | `float \| None` | no       | Uncalibrated model output, 0–1. |
| `calibrated_probability`   | `float \| None` | no       | **Only** set this if a real calibration method (e.g. Platt scaling, isotonic regression) was actually applied. Never copy `raw_probability` into this field. |
| `calibration_method`       | `str \| None`   | no       | Name of the calibration method used, required if `calibrated_probability` is set. |
| `model_name`               | `str`           | yes      | e.g. `"DementiaNet Research Model"`. |
| `model_version`            | `str`           | yes      | Semantic version string. |
| `inference_mode`           | `str`           | yes      | `"mock"` or `"real"`. |
| `status`                   | `str`           | yes      | `"completed"` or `"error"`. |
| `processing_time`          | `float \| None` | no       | Seconds taken for inference. |
| `disclaimer`               | `str`           | no       | Optional extra disclaimer text shown alongside the standard one. |

## Rules

- **Never** report `raw_probability` as `calibrated_probability`. If no
  calibration has been applied, leave `calibrated_probability` and
  `calibration_method` as `None` — the frontend will display the raw
  value labeled as "uncalibrated" instead.
- **Never** invent a confidence score. Confidence and probability are
  different concepts; only return a confidence-like field if it is
  scientifically defined for your model and documented here.
- The backend assumes **no particular audio preprocessing format** —
  if your model requires resampling, mono conversion, or feature
  extraction, perform it inside your own pipeline before or within
  `predict_audio`. The API layer passes the raw uploaded file path only.
- Mock mode must always set `inference_mode: "mock"`; switching to the
  real model must set `inference_mode: "real"`.
- Do not change the shape of this dictionary without updating
  `app/schemas/assessment.py` and this document together.

## Database field mapping

Returned dict keys map 1:1 onto columns of the `assessments` table
(`app/models/assessment.py`), with `prediction`, `raw_probability`,
`calibrated_probability`, `calibration_method`, `model_name`,
`model_version`, `inference_mode`, `status`, and `processing_time` all
persisted directly.
