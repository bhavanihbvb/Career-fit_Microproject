"""Input validation utilities for PDF/DOCX resumes and Job Descriptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ValidationResult:
    """Result of validating a user input field."""

    valid: bool
    error: Optional[str] = None


def validate_uploaded_resume(uploaded_file: object | None) -> ValidationResult:
    """Validate an uploaded PDF or DOCX resume file."""
    if uploaded_file is None:
        return ValidationResult(False, "Please upload a resume file (.pdf or .docx).")

    name = (getattr(uploaded_file, "name", "") or "").lower()
    if not (name.endswith(".pdf") or name.endswith(".docx")):
        return ValidationResult(
            False,
            f"Unsupported file type ('{getattr(uploaded_file, 'name', '')}'). Please upload a PDF or DOCX resume.",
        )

    try:
        raw_bytes = uploaded_file.getvalue()
    except Exception as exc:
        return ValidationResult(False, f"Could not read the uploaded file: {exc}")

    if not raw_bytes or len(raw_bytes) < 64:
        return ValidationResult(False, "The uploaded resume file appears to be empty.")

    if name.endswith(".pdf") and not raw_bytes[:1024].lstrip().startswith(b"%PDF"):
        return ValidationResult(
            False,
            "Invalid or corrupted PDF file. Please upload a valid PDF document.",
        )

    # DOCX files are ZIP archives beginning with PK
    if name.endswith(".docx") and not raw_bytes[:4].startswith(b"PK"):
        return ValidationResult(
            False,
            "Invalid or corrupted DOCX file. Please upload a valid Word (.docx) document.",
        )

    return ValidationResult(True)


def validate_job_description(jd_text: str | None) -> ValidationResult:
    """Validate that a non-empty, meaningful job description is provided."""
    text = (jd_text or "").strip()
    if not text:
        return ValidationResult(
            False,
            "Job description cannot be empty. Select a role or paste a custom job description.",
        )
    if len(text.split()) < 8:
        return ValidationResult(
            False,
            "Job description is too short to analyze. Please provide detailed role requirements.",
        )
    return ValidationResult(True)
