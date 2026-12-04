"""
Validates uploaded audio before it is stored or processed. Kept
separate from the API route so the same rules apply regardless of
which endpoint accepts a file in the future.
"""
from pathlib import Path
from fastapi import UploadFile

from app.config import settings


class AudioValidationError(Exception):
    pass


def validate_upload(upload: UploadFile) -> None:
    if not upload.filename:
        raise AudioValidationError("No filename provided.")

    ext = Path(upload.filename).suffix.lower()
    if ext not in settings.allowed_audio_extensions:
        allowed = ", ".join(settings.allowed_audio_extensions)
        raise AudioValidationError(
            f"Unsupported audio format '{ext}'. Allowed formats: {allowed}."
        )

    # Browser MediaRecorder output (e.g. "audio/webm;codecs=opus") still
    # starts with "audio/", so it passes this check without changes.
    allowed_mime_prefixes = ("audio/",)
    if upload.content_type and not upload.content_type.startswith(allowed_mime_prefixes):
        raise AudioValidationError(
            f"Unexpected content type '{upload.content_type}' for an audio upload."
        )


def get_audio_format(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")
