"""Dynamic PDF and DOCX resume text extraction and 16-field structured parser."""

from __future__ import annotations

import io
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import docx
import fitz  # PyMuPDF
from PIL import Image

from modules.skill_extractor import extract_categorized_resume_skills

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None  # type: ignore[assignment]

SECTION_HEADINGS: dict[str, list[str]] = {
    "summary": [
        "summary",
        "professional summary",
        "career objective",
        "objective",
        "profile",
        "about me",
    ],
    "education": [
        "education",
        "academic background",
        "academic qualification",
        "academic qualifications",
        "qualifications",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "skills & tools",
        "technologies",
        "tech stack",
        "key skills",
    ],
    "work_experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "career history",
    ],
    "internships": [
        "internships",
        "internship",
        "internship experience",
        "industrial training",
    ],
    "projects": [
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "selected projects",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "courses & certifications",
        "licenses & certifications",
        "training & certifications",
    ],
    "achievements": [
        "achievements",
        "honors & awards",
        "awards",
        "honors",
        "accomplishments",
    ],
}

BULLET_PREFIX_RE = re.compile(
    r"^\s*(?:[•\-\*\u2022\u25aa\u25cf\u2013\u2014]+|\d+[.)])\s+"
)


def _configure_tesseract() -> bool:
    """Locate Tesseract binary if installed on PATH or standard Windows locations."""
    if pytesseract is None:
        return False
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return True
    on_path = shutil.which("tesseract")
    if on_path:
        pytesseract.pytesseract.tesseract_cmd = on_path
        return True
    for candidate in (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ):
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return True
    return False


def _normalize_text(raw_text: str) -> str:
    cleaned = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    normalized: list[str] = []
    prev_blank = False
    for line in cleaned:
        if not line:
            if not prev_blank:
                normalized.append("")
            prev_blank = True
        else:
            normalized.append(line)
            prev_blank = False
    return "\n".join(normalized).strip()


def extract_text_from_pdf(source: bytes | str | Path) -> dict[str, Any]:
    """Extract text from PDF via PyMuPDF with Tesseract OCR fallback for scanned PDFs."""
    try:
        doc = (
            fitz.open(str(source))
            if isinstance(source, (str, Path))
            else fitz.open(stream=source, filetype="pdf")
        )
    except Exception as exc:
        return {
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "is_readable": False,
            "used_ocr": False,
            "ocr_available": _configure_tesseract(),
            "error": f"Unable to open PDF file: {exc}",
        }

    pages_text: list[str] = []
    used_ocr = False
    ocr_note: str | None = None
    page_count = 0

    try:
        page_count = len(doc)
        for page in doc:
            pages_text.append(page.get_text("text"))

        combined = _normalize_text("\n".join(pages_text))
        word_count = len(re.findall(r"\b\w+\b", combined))

        if word_count < 25 and page_count > 0:
            if _configure_tesseract() and pytesseract is not None:
                ocr_pages: list[str] = []
                for page in doc:
                    pix = page.get_pixmap(dpi=220)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_pages.append(pytesseract.image_to_string(img))
                ocr_text = _normalize_text("\n".join(ocr_pages))
                ocr_words = len(re.findall(r"\b\w+\b", ocr_text))
                if ocr_words > word_count:
                    combined = ocr_text
                    word_count = ocr_words
                    used_ocr = True
            else:
                ocr_note = (
                    "Scanned PDF detected, and Tesseract OCR is not available on this machine."
                )
    except Exception as exc:
        return {
            "text": "",
            "page_count": page_count,
            "word_count": 0,
            "is_readable": False,
            "used_ocr": False,
            "ocr_available": _configure_tesseract(),
            "error": f"Error extracting PDF text: {exc}",
        }
    finally:
        doc.close()

    is_readable = word_count >= 20
    return {
        "text": combined,
        "page_count": page_count,
        "word_count": word_count,
        "is_readable": is_readable,
        "used_ocr": used_ocr,
        "ocr_available": _configure_tesseract(),
        "error": None
        if is_readable
        else (ocr_note or "No readable text could be extracted from this PDF."),
    }


def extract_text_from_docx(source: bytes | str | Path) -> dict[str, Any]:
    """Extract text from paragraphs and tables of a DOCX resume."""
    try:
        document = (
            docx.Document(str(source))
            if isinstance(source, (str, Path))
            else docx.Document(io.BytesIO(source))
        )
    except Exception as exc:
        return {
            "text": "",
            "page_count": 1,
            "word_count": 0,
            "is_readable": False,
            "used_ocr": False,
            "ocr_available": False,
            "error": f"Unable to open DOCX file: {exc}",
        }

    lines: list[str] = []
    for para in document.paragraphs:
        if para.text and para.text.strip():
            lines.append(para.text.strip())

    # Many Word resume templates place sections inside tables
    for table in document.tables:
        for row in table.rows:
            row_cells = [
                cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()
            ]
            if row_cells:
                # Deduplicate merged cells repeating identical text
                unique_cells = list(dict.fromkeys(row_cells))
                if len(unique_cells) >= 2 and _match_section_heading(unique_cells[0]):
                    lines.extend(unique_cells)
                else:
                    lines.append(" | ".join(unique_cells))

    combined = _normalize_text("\n".join(lines))
    word_count = len(re.findall(r"\b\w+\b", combined))
    is_readable = word_count >= 20
    return {
        "text": combined,
        "page_count": 1,
        "word_count": word_count,
        "is_readable": is_readable,
        "used_ocr": False,
        "ocr_available": False,
        "error": None
        if is_readable
        else "The uploaded DOCX file contains too little readable text.",
    }


def extract_resume_text(source: bytes | str | Path, filename: str = "") -> dict[str, Any]:
    """Dispatch extraction cleanly based on file extension (.pdf or .docx)."""
    target_name = filename.lower() if filename else str(source).lower()
    if target_name.endswith(".docx"):
        return extract_text_from_docx(source)
    return extract_text_from_pdf(source)


def _match_section_heading(line: str) -> str | None:
    stripped = re.sub(r"[:|\-–—_]+$", "", line).strip()
    stripped = re.sub(r"^[\W_]+", "", stripped).strip()
    if not stripped or len(stripped) > 48:
        return None
    lower = stripped.lower()
    for section_key, aliases in SECTION_HEADINGS.items():
        if lower in aliases:
            return section_key
    return None


def parse_sections(text: str) -> dict[str, str]:
    """Split resume text into named sections based on headings."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        heading = _match_section_heading(line)
        if heading:
            current = heading
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def extract_contact_info(text: str) -> dict[str, str | None]:
    """Extract name, email, phone, LinkedIn, and GitHub dynamically (None if absent)."""
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,5}",
        text,
    )
    linkedin_match = re.search(
        r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_.-]+/?",
        text,
        re.IGNORECASE,
    )
    github_match = re.search(
        r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?",
        text,
        re.IGNORECASE,
    )

    name: str | None = None
    skip_tokens = {
        "resume", "curriculum vitae", "cv", "email", "phone", "mobile",
        "github", "linkedin", "portfolio", "address",
    }
    for line in text.splitlines()[:10]:
        candidate = line.strip()
        if not candidate:
            continue
        low = candidate.lower()
        if "@" in candidate or "http" in low or "github.com" in low or "linkedin.com" in low:
            continue
        if any(tok in low for tok in skip_tokens) or _match_section_heading(candidate):
            continue
        if sum(ch.isdigit() for ch in candidate) >= 2:
            continue
        words = candidate.split()
        if 1 <= len(words) <= 5 and all(re.match(r"^[A-Za-z.\-']+$", w) for w in words):
            name = candidate
            break

    return {
        "name": name,
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0).strip() if phone_match else None,
        "linkedin": linkedin_match.group(0) if linkedin_match else None,
        "github": github_match.group(0) if github_match else None,
    }


def _extract_list_section(section_text: str) -> list[str]:
    if not section_text:
        return []
    return [
        BULLET_PREFIX_RE.sub("", line).strip()
        for line in section_text.splitlines()
        if BULLET_PREFIX_RE.sub("", line).strip()
    ]


def _is_entry_title(line: str, next_line: str | None = None) -> bool:
    if not line or BULLET_PREFIX_RE.match(line):
        return False
    wc = len(line.split())
    if wc > 16 or (line.endswith(".") and wc > 6):
        return False
    if "|" in line or "—" in line or "–" in line:
        return True
    if next_line and BULLET_PREFIX_RE.match(next_line):
        return True
    return (not line.endswith(".")) and wc <= 10


def _parse_structured_entries(section_text: str) -> list[dict[str, Any]]:
    if not section_text:
        return []
    lines = [line.strip() for line in section_text.splitlines()]
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for idx, line in enumerate(lines):
        if not line:
            if current is not None and (current["bullets"] or current["description_lines"]):
                entries.append(current)
                current = None
            continue
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        is_bullet = bool(BULLET_PREFIX_RE.match(line))

        if not is_bullet and _is_entry_title(line, next_line):
            if current is not None:
                entries.append(current)
            current = {"title": line, "bullets": [], "description_lines": []}
        else:
            clean = BULLET_PREFIX_RE.sub("", line).strip()
            if current is None:
                current = {
                    "title": clean[:60] + ("..." if len(clean) > 60 else ""),
                    "bullets": [clean] if is_bullet else [],
                    "description_lines": [] if is_bullet else [clean],
                }
            else:
                if is_bullet:
                    current["bullets"].append(clean)
                else:
                    current["description_lines"].append(clean)

    if current is not None:
        entries.append(current)

    normalized: list[dict[str, Any]] = []
    for entry in entries:
        parts = entry["bullets"] + entry["description_lines"]
        desc = " ".join(parts).strip()
        normalized.append(
            {
                "title": entry["title"],
                "bullets": entry["bullets"],
                "description": desc,
                "raw_text": f"{entry['title']}\n{desc}".strip(),
            }
        )
    return normalized


MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def extract_total_experience(
    text: str,
    work_experience: list[dict[str, Any]],
    internships: list[dict[str, Any]],
) -> str | None:
    """Extract total experience only when explicitly stated or supported by experience dates."""
    explicit = re.search(
        r"\b(\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?))\s+(?:of\s+)?(?:experience|exp)\b",
        text,
        re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).strip()

    exp_text = "\n".join(
        e.get("raw_text", "") for e in (work_experience + internships)
    )
    if not exp_text.strip():
        return None

    now = datetime.now()
    total_months = 0

    # Match month-year ranges like "Jan 2022 - Present" or "May 2023 - Jul 2023"
    m_range = re.findall(
        r"\b([A-Za-z]{3,9})\s+(20\d{2}|19\d{2})\s*[-–—to]+\s*(?:(present|current|now)|([A-Za-z]{3,9})\s+(20\d{2}|19\d{2}))\b",
        exp_text,
        re.IGNORECASE,
    )
    for start_m, start_y, present, end_m, end_y in m_range:
        sm = MONTH_MAP.get(start_m.lower())
        sy = int(start_y)
        if not sm:
            continue
        if present:
            ey, em = now.year, now.month
        else:
            em = MONTH_MAP.get((end_m or "").lower())
            ey = int(end_y)
        if em and (ey, em) >= (sy, sm):
            total_months += (ey - sy) * 12 + (em - sm) + 1

    # Fallback to year-only ranges inside work/internship lines if no month ranges found
    if total_months == 0:
        y_range = re.findall(
            r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(present|current|now|20\d{2}|19\d{2})\b",
            exp_text,
            re.IGNORECASE,
        )
        for sy_str, ey_str in y_range:
            sy = int(sy_str)
            ey = now.year if ey_str.lower() in {"present", "current", "now"} else int(ey_str)
            if ey >= sy:
                total_months += max(12, (ey - sy) * 12)

    if total_months <= 0:
        return None
    if total_months < 12:
        return f"{total_months} month(s) (from stated dates)"
    years = round(total_months / 12.0, 1)
    return f"{years} year(s) (from stated dates)"


def parse_resume(source: bytes | str | Path, filename: str = "") -> dict[str, Any]:
    """Extract text and dynamically parse all 16 resume fields."""
    extracted = extract_resume_text(source, filename=filename)
    if not extracted["is_readable"]:
        return {
            "text": extracted["text"],
            "page_count": extracted["page_count"],
            "word_count": extracted["word_count"],
            "is_readable": False,
            "used_ocr": extracted["used_ocr"],
            "error": extracted["error"],
            "contact": {
                "name": None,
                "email": None,
                "phone": None,
                "linkedin": None,
                "github": None,
            },
            "summary": None,
            "education": [],
            "work_experience": [],
            "internships": [],
            "total_experience": None,
            "skills": {
                "technical_skills": [],
                "programming_languages": [],
                "frameworks_libraries": [],
                "databases": [],
                "cloud_devops": [],
                "tools_technologies": [],
                "other_technical": [],
                "soft_skills": [],
                "all_skills": [],
            },
            "projects": [],
            "certifications": [],
            "achievements": [],
            "sections": {},
        }

    text = extracted["text"]
    sections = parse_sections(text)
    contact = extract_contact_info(text)
    skills = extract_categorized_resume_skills(text, sections)

    education = _extract_list_section(sections.get("education", ""))
    certifications = _extract_list_section(sections.get("certifications", ""))
    achievements = _extract_list_section(sections.get("achievements", ""))

    raw_work = _parse_structured_entries(sections.get("work_experience", ""))
    explicit_internships = _parse_structured_entries(sections.get("internships", ""))
    work_experience: list[dict[str, Any]] = []
    internships: list[dict[str, Any]] = list(explicit_internships)
    for entry in raw_work:
        if "intern" in entry["title"].lower():
            internships.append(entry)
        else:
            work_experience.append(entry)

    projects = _parse_structured_entries(sections.get("projects", ""))
    total_experience = extract_total_experience(text, work_experience, internships)

    return {
        "text": text,
        "page_count": extracted["page_count"],
        "word_count": extracted["word_count"],
        "is_readable": True,
        "used_ocr": extracted["used_ocr"],
        "error": None,
        "contact": contact,
        "summary": sections.get("summary") or None,
        "education": education,
        "work_experience": work_experience,
        "internships": internships,
        "total_experience": total_experience,
        "skills": skills,
        "projects": projects,
        "certifications": certifications,
        "achievements": achievements,
        "sections": sections,
    }
