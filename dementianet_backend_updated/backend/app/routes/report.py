import os
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.assessment import Assessment
from app.schemas.assessment import ReportMetaResponse
from app.services.report_generator import generate_report_pdf

router = APIRouter(tags=["report"])


def _get_assessment_or_404(assessment_id: str, db: Session) -> Assessment:
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    return assessment


@router.get("/report/{assessment_id}", response_model=ReportMetaResponse)
def report_meta(assessment_id: str, db: Session = Depends(get_db)):
    assessment = _get_assessment_or_404(assessment_id, db)
    return ReportMetaResponse(
        assessment_id=assessment.id,
        report_ready=assessment.status == "completed",
        download_url=f"/report/{assessment.id}/download",
    )


@router.get("/report/{assessment_id}/download")
def report_download(assessment_id: str, db: Session = Depends(get_db)):
    assessment = _get_assessment_or_404(assessment_id, db)

    if assessment.status != "completed":
        raise HTTPException(status_code=409, detail="Assessment is not yet completed.")

    pdf_path = generate_report_pdf(assessment)
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=500, detail="Failed to generate report.")

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"DementiaNet-Report-{assessment.id}.pdf",
    )
