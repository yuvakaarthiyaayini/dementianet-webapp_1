# DementiaNet backend — research integration package

This package connects the supplied FastAPI backend to the supplied two DementiaNet model bundles and feature runtime.

## Important model limitation (read before deployment)

The two supplied `.joblib` bundles contain:
- an sklearn `pipeline`
- `feature_columns`
- model metadata and test metrics

They **do not contain a probability calibrator**. The supplied `audio_inference.py` expected a `calibrator` and therefore could not load these exact bundles as written. This package adapts inference to use each pipeline's native `predict()` class and `decision_function()` score.

**Decision scores are not probabilities.** The API therefore returns no raw or calibrated probability. The two candidate classifications are combined into the existing `prediction` text field. A disagreement is explicitly reported. Do not display these results as a diagnosis, clinical risk percentage, or medical advice.

## Included files

- `app/` — original FastAPI application with real inference service connected
- `audio_inference.py` — adapter adjusted to accept the supplied uncalibrated bundles
- `dementianet_feature_runtime.py` — supplied feature extraction runtime
- `models/` — both supplied model bundles in the paths expected by the adapter
- `requirements.txt` — API and inference dependencies
- `render.yaml` — example Render deployment configuration

## Run locally

Use Python 3.11. The PyTorch wheels should be CPU-only. In a clean virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` and test `POST /predict` with a short supported speech recording.

The first prediction downloads the pinned WavLM backbone and the SER model into `HF_CACHE_DIR` (default: `backend/model_cache`). Allow significant disk space, memory, and startup time. The service is CPU-oriented and may take several minutes for the first inference.

## Environment variables

- `CORS_ORIGINS` — comma-separated frontend origins
- `DATABASE_URL` — use managed PostgreSQL for persistent production records
- `MODEL_ARTIFACT_ROOT` — defaults to `backend/models`
- `DEMENTIANET_RUNTIME_PATH` — defaults to `backend/dementianet_feature_runtime.py`
- `HF_CACHE_DIR` — Hugging Face model cache location
- `MAX_UPLOAD_SIZE_MB` — default 25
- `AUDIO_TEMP_DIR`, `REPORT_DIR` — temporary upload and report folders

## Before production deployment

1. Run the local test above with representative audio and confirm all expected features are present for both model schemas.
2. Verify predictions against the same preprocessing and feature-generation protocol used during model evaluation.
3. Add and validate a calibration step only if you have a separately trained and validated calibrator. Do not convert decision scores to percentages by applying an arbitrary sigmoid.
4. Test memory, inference time, and concurrent requests on the intended hosting instance.
5. Configure a persistent PostgreSQL database. The default SQLite database may not persist on ephemeral hosting.
6. Configure the exact GitHub Pages origin in `CORS_ORIGINS`.

The provided Render configuration uses a paid Starter instance because the PyTorch/WavLM/SER stack is too heavy to assume it will work on a free instance. Check current provider limits before deploying. The model cache must be on persistent storage if you want to avoid repeated downloads; adjust the cache path to match the persistent disk mount.

## Research metrics in the supplied bundles

- SGD WavLM mean + acoustic: accuracy 0.6429; balanced accuracy 0.6220; dementia sensitivity/recall 0.4762.
- LinearSVC WavLM std + acoustic + paralinguistic: accuracy 0.6837; balanced accuracy 0.6845; dementia sensitivity/recall 0.6905.

These are the metrics stored in the supplied model artifacts, not independent clinical validation. Dataset split details and confidence intervals should accompany any research publication or public-facing performance claim.
