"""
Safe temporary-file handling for uploaded audio. Every stored file gets
a unique, non-guessable name; nothing is ever exposed via a public
static URL, and callers are expected to delete files once inference
has completed (see delete_temp_audio).
"""
import os
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.config import settings

CHUNK_SIZE = 1024 * 1024  # 1MB


def save_upload_to_temp(upload: UploadFile, assessment_id: str) -> str:
    ext = Path(upload.filename or "").suffix.lower() or ".bin"
    safe_name = f"{assessment_id}_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = os.path.join(settings.audio_temp_dir, safe_name)

    size = 0
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    with open(dest_path, "wb") as out_file:
        while True:
            chunk = upload.file.read(CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                out_file.close()
                os.remove(dest_path)
                raise ValueError(
                    f"File exceeds the {settings.max_upload_size_mb}MB size limit."
                )
            out_file.write(chunk)

    return dest_path


def delete_temp_audio(path: str) -> None:
    """Remove a temporary audio file once it is no longer needed.
    Called after inference completes (success or failure) so raw audio
    is never retained longer than necessary."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
