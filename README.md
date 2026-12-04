# DementiaNet — Voice-Based Dementia Screening Research Platform

> **Experimental research prototype.** Not a clinically validated diagnostic
> tool. Not a medical device. All predictions in this build are mock/demo
> output for UI and infrastructure development only.

## 1. Introduction

DementiaNet is a research platform exploring speech and acoustic biomarkers
for experimental dementia screening. This repository contains the website,
backend infrastructure, and API — **not** the machine learning model, which
is developed separately. The backend is built around a clean, replaceable
inference interface so the real model can be dropped in later with minimal
changes (see `docs/api-contract.md`).

## 2. Architecture

```
Browser (React SPA)
        │  HTTPS (Axios)
        ▼
FastAPI backend  ──►  SQLite (assessments)
        │
        ▼
inference_service.py  ──►  mock_predictor.py   (today)
                       ──►  real AI model        (future, plugged in by researcher)
```

- Frontend and backend are fully decoupled and communicate only over the
  documented REST API.
- The inference layer is isolated behind a single function
  (`predict_audio`) so the AI researcher's model can replace the mock
  without touching routes, schemas, or the frontend.

## 3. Technology Stack

**Frontend:** React, Vite, Tailwind CSS, React Router DOM, Axios, Lucide
React, Recharts.

**Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite
(PostgreSQL-ready), ReportLab.

**Deployment:** GitHub Pages (frontend), Render (backend), GitHub Actions
(CI/CD for the frontend).

## 4. Directory Structure

```
dementianet-webapp/
├── frontend/           React + Vite SPA
│   ├── src/
│   │   ├── components/ Navbar, Footer, waveform visual, badges, disclaimer, TechCard
│   │   ├── pages/       Home, About, Technology, Research, Contact, Assessment, Results, Report
│   │   ├── hooks/        useAudioRecorder.js — MediaRecorder-based mic recording
│   │   └── services/    api.js — single Axios client
│   └── vite.config.js
│
├── backend/             FastAPI application
│   └── app/
│       ├── main.py
│       ├── config.py
│       ├── database.py
│       ├── models/       SQLAlchemy models
│       ├── schemas/       Pydantic request/response models
│       ├── routes/        health, model-info, predict, assessment, report
│       ├── services/      audio_validator, mock_predictor, inference_service, report_generator
│       └── utils/         file_handler
│
├── docs/
│   └── api-contract.md  Contract for the future AI integration
│
├── .github/workflows/deploy.yml   GitHub Pages CI/CD
└── README.md
```

## 5. Local Development

### Prerequisites
- Node.js 18+ and npm
- Python 3.11+

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # edit CORS_ORIGINS etc. as needed
uvicorn app.main:app --reload --port 8000
```

The API is now live at `http://localhost:8000` (interactive docs at
`http://localhost:8000/docs`).

### Frontend

```bash
cd frontend
cp .env.example .env            # set VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev
```

The app is now live at `http://localhost:5173`.

## 6. API Endpoints

| Method | Path                            | Description |
|--------|----------------------------------|--------------|
| GET    | `/health`                        | API status, name, version |
| GET    | `/model-info`                    | Model name/version, mock vs. real status |
| POST   | `/predict`                       | Upload audio (`multipart/form-data`, field `audio_file`), run inference |
| GET    | `/assessment/{assessment_id}`    | Fetch a stored assessment |
| GET    | `/report/{assessment_id}`        | Report metadata / readiness |
| GET    | `/report/{assessment_id}/download` | Download the generated PDF report |

Full request/response field definitions: `docs/api-contract.md`.

## 7. Get Started Page — Two Audio Input Methods

The Get Started page (`/assessment`) offers two ways to provide a speech sample,
shown as two side-by-side cards:

- **Record Your Voice** — uses the browser's `MediaRecorder` API. Requests
  microphone permission, shows a live timer, supports pause/resume/stop,
  playback before submitting, "Record Again", and delete. Handles permission
  denial, no microphone found, unsupported browsers, and empty recordings.
- **Upload Audio** — the original drag-and-drop/browse upload flow, now
  additionally accepting `.m4a`, `.webm`, and `.ogg` alongside WAV/MP3/FLAC.

Only one method is active at a time (selecting one disables the other until
cleared), and **both** feed the same `Start Analysis` button, which sends the
audio — recording or upload — through the identical `POST /predict` call in
`src/services/api.js`. There is no separate backend path for recordings: the
FastAPI server validates, stores, and runs inference on whatever audio file
it receives, regardless of input method.

## 8. Mock Prediction Mode

`app/services/mock_predictor.py` returns a randomized, clearly-labeled
(`inference_mode: "mock"`) demonstration result so the full upload → result
→ report flow can be built and tested before the real model exists. See
Section 9 for how to replace it.

## 9. Testing Locally

With the backend running:

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model-info

# Upload and predict (replace path to a real audio file)
curl -X POST http://localhost:8000/predict \
  -F "audio_file=@/path/to/sample.wav"

# Fetch an assessment (use the id returned above)
curl http://localhost:8000/assessment/DN-XXXXXXXXXX

# Download the PDF report
curl -OJ http://localhost:8000/report/DN-XXXXXXXXXX/download
```

Also verify:
- Uploading a non-audio file is rejected with a 400 error.
- Uploading a file over the size limit is rejected with a 400 error.
- `npm run build` in `frontend/` completes without errors.

> Note: this repository's Python files have been syntax-checked
> (`py_compile`), but end-to-end execution (installing npm/pip packages,
> running the servers) should be verified in an environment with normal
> internet access, since package installation requires network access.

## 10. Future AI Model Integration

1. Implement your model's inference logic anywhere in the backend
   (e.g. a new `app/services/real_predictor.py` or a separate package).
2. In `app/services/inference_service.py`, replace the call to
   `predict_audio_mock` with a call into your implementation.
3. Return a dict matching the shape documented in `docs/api-contract.md`,
   setting `inference_mode: "real"`.
4. Set `mock_mode = False` in `app/config.py` so `/model-info` reports
   the model as active.
5. No frontend changes should be required.

## 11. Deployment

### Frontend — GitHub Pages

1. Push this repository to GitHub.
2. In **Settings → Pages**, set the source to **GitHub Actions**.
3. In **Settings → Secrets and variables → Actions**, add a secret
   `VITE_API_BASE_URL` pointing to your deployed Render backend URL.
4. Push to `main` — `.github/workflows/deploy.yml` builds and deploys
   the frontend automatically. The workflow sets `VITE_BASE_PATH` to
   `/<repo-name>/` automatically so React Router works under the Pages
   subpath.

### Backend — Render

1. Create a new **Web Service** on Render, pointing at the `backend/`
   directory (or use the included `render.yaml` via Render's Blueprint
   feature).
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Set environment variables: `CORS_ORIGINS` (your GitHub Pages URL),
   `DATABASE_URL`, `AUDIO_TEMP_DIR`, `REPORT_DIR`.

**Render filesystem note:** Render's free-tier filesystem is ephemeral —
files written to disk (including the SQLite database and temporary audio)
do not persist across deploys or restarts. For production use beyond
demonstration purposes, use Render's persistent disks or an external
PostgreSQL database (e.g. Render PostgreSQL, Supabase) by setting
`DATABASE_URL` accordingly — no code changes are needed since the data
layer uses SQLAlchemy.

### GitHub Actions

`.github/workflows/deploy.yml` checks out the repo, installs frontend
dependencies, builds the Vite app, and deploys it to GitHub Pages on every
push to `main` that touches `frontend/`.

## 12. Security & Privacy Notes

- Uploaded audio is validated for format/size, stored under a
  non-guessable temporary filename, and deleted immediately after
  inference completes.
- No audio or personal information is logged.
- No raw audio is embedded in PDF reports.
- Uploaded audio is never exposed via a public static URL.
- This project makes no claims of regulatory or medical-data-security
  certification.

## 13. Disclaimer

DementiaNet is an experimental research prototype only. It is not a
clinically validated diagnostic tool, is not affiliated with any medical
institution unless explicitly stated, and must not be used to make medical
decisions.
