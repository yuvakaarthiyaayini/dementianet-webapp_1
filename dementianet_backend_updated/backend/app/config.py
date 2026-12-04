"""
Centralized configuration. Everything environment-specific is read from
env vars (with sane local defaults) so nothing is hardcoded between
local development, Render, and any future hosting target.
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "DementiaNet API"
    app_version: str = "0.1.0"
    app_env: str = os.getenv("APP_ENV", "development")

    cors_origins: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )

    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./dementianet.db")

    audio_temp_dir: str = os.getenv("AUDIO_TEMP_DIR", "./tmp_audio")
    report_dir: str = os.getenv("REPORT_DIR", "./tmp_reports")

    max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
    # .webm/.ogg are the typical output of the browser MediaRecorder API
    # used for live microphone recording; .m4a is included per spec for
    # broader upload compatibility.
    allowed_audio_extensions: tuple = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus")

    # Model metadata surfaced by /model-info. Flip to False and update
    # inference_mode once a real model is wired into inference_service.py.
    mock_mode: bool = False
    model_name: str = "DementiaNet Research Candidate Models"
    model_version: str = "research-bundles-2026-12-03"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    class Config:
        env_file = ".env"


settings = Settings()

os.makedirs(settings.audio_temp_dir, exist_ok=True)
os.makedirs(settings.report_dir, exist_ok=True)
