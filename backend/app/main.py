"""
DementiaNet backend entry point. Wires together config, database,
and route modules. Business logic lives in app/services — this file
should stay thin.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.routes import health, model_info, predict, assessment, report

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend API for the DementiaNet research platform. Serves audio "
        "assessment, mock/real inference results, and PDF report generation. "
        "Experimental research prototype — not a medical device."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(model_info.router)
app.include_router(predict.router)
app.include_router(assessment.router)
app.include_router(report.router)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/")
def root():
    return {
        "message": "DementiaNet API is running.",
        "docs": "/docs",
        "health": "/health",
    }
