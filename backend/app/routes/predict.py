"""
POST /predict — accepts an audio upload, validates it, stores it
temporarily, runs it through the (currently mock) inference service,
persists the result, and cleans up the temporary audio file.
"""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.assessment import Assessment, generate_assessment_id
from app.schemas.assessment import AssessmentResponse
from app.services.audio_validator import validate_upload, AudioValidationError, get_audio_format
from app.services.inference_service import predict_audio
from app.utils.file_handler import save_upload_to_temp, delete_temp_audio

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=AssessmentResponse)
async def predict(
    audio_file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    # 1. Validate audio format
    try:
        validate_upload(audio_file)
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 2. Generate assessment ID
    assessment_id = generate_assessment_id()

    # 3. Store the audio temporarily (also validates file size)
    try:
        temp_path = save_upload_to_temp(audio_file, assessment_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 4. Create an assessment record
    assessment = Assessment(
        id=assessment_id,
        filename=audio_file.filename,
        audio_format=get_audio_format(audio_file.filename),
        status="processing",
    )
    db.add(assessment)
    db.commit()
    db.refresh(assessment)

    # 5. Call the prediction service (mock today, real model later —
    #    see app/services/inference_service.py)
    try:
        result = predict_audio(temp_path)

        assessment.prediction = result.get("prediction")
        assessment.raw_probability = result.get("raw_probability")
        assessment.calibrated_probability = result.get("calibrated_probability")
        assessment.calibration_method = result.get("calibration_method")
        assessment.model_name = result.get("model_name")
        assessment.model_version = result.get("model_version")
        assessment.inference_mode = result.get("inference_mode")
        assessment.processing_time = result.get("processing_time")
        assessment.status = result.get("status", "completed")

    except Exception as exc:  # noqa: BLE001 — surface as a structured error, never a crash
        assessment.status = "error"
        assessment.error_message = "Inference failed. Please try again."
        db.commit()
        # Clean up temp audio even on failure.
        delete_temp_audio(temp_path)
        raise HTTPException(status_code=500, detail="Audio analysis failed.") from exc

    db.commit()
    db.refresh(assessment)

    # 6. Delete temporary audio now that inference has completed.
    delete_temp_audio(temp_path)

    return assessment
