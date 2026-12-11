"""Transparent 10-point ATS compatibility evaluator (non-proprietary heuristic)."""

from __future__ import annotations

import re
from typing import Any


def evaluate_ats_compatibility(
    resume_data: dict[str, Any],
    match_result: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate 10 transparent ATS compatibility factors from extracted resume & JD data."""
    text = resume_data.get("text", "")
    word_count = resume_data.get("word_count", 0)
    page_count = resume_data.get("page_count", 0)
    is_readable = resume_data.get("is_readable", False)
    used_ocr = resume_data.get("used_ocr", False)
    contact = resume_data.get("contact", {})
    sections = resume_data.get("sections", {})
    education = resume_data.get("education", [])
    tech_skills = resume_data.get("skills", {}).get("technical_skills", [])
    work_exp = resume_data.get("work_experience", [])
    internships = resume_data.get("internships", [])
    projects = resume_data.get("projects", [])

    # 1. Contact information
    has_name = bool(contact.get("name"))
    has_email = bool(contact.get("email"))
    has_phone = bool(contact.get("phone"))
    contact_pts = 10 if (has_name and has_email and has_phone) else (5 if (has_email or has_phone) else 0)

    # 2. Resume section structure (at least 3 distinct logical sections)
    core_sections_count = len(
        [s for s in ("education", "skills", "projects", "work_experience", "internships", "summary") if s in sections]
    )
    structure_pts = 10 if core_sections_count >= 3 else (5 if core_sections_count >= 2 else 0)

    # 3. Standard headings
    standard_hits = [
        s for s in ("education", "skills", "projects", "work_experience", "internships") if s in sections
    ]
    headings_pts = 10 if len(standard_hits) >= 3 else (5 if len(standard_hits) >= 2 else 0)

    # 4. Keyword relevance (matched + 0.5*partial vs JD)
    matched_pct = match_result.get("matched_pct", 0.0)
    partial_pct = match_result.get("partial_pct", 0.0)
    kw_coverage = min(100.0, matched_pct + 0.5 * partial_pct)
    keyword_pts = round((kw_coverage / 100.0) * 15.0, 1)

    # 5. Formatting consistency (clean line lengths, no excessive single-line walls > 55 words)
    long_lines = [l for l in text.splitlines() if len(l.split()) > 55]
    bullet_lines = [l for l in text.splitlines() if re.match(r"^\s*[•\-\*\u2022]", l)]
    fmt_ok = len(long_lines) <= 2 and (1 <= page_count <= 2)
    formatting_pts = 10 if (fmt_ok and len(bullet_lines) >= 2) else (6 if fmt_ok else 3)

    # 6. Parsing quality
    parsing_pts = 15 if (is_readable and not used_ocr and word_count >= 120) else (8 if is_readable else 0)

    # 7. Education section
    edu_pts = 8 if len(education) >= 1 else 0

    # 8. Skills section
    skills_pts = 8 if ("skills" in sections and len(tech_skills) >= 4) else (4 if len(tech_skills) >= 2 else 0)

    # 9. Experience section
    exp_entries = work_exp + internships
    exp_pts = 7 if any(len(e.get("description", "").split()) >= 6 for e in exp_entries) else (3 if exp_entries else 0)

    # 10. Project section
    proj_pts = 7 if any(len(p.get("description", "").split()) >= 6 for p in projects) else (3 if projects else 0)

    checks = [
        {
            "factor": "Contact Information",
            "passed": contact_pts == 10,
            "points": contact_pts,
            "max_points": 10,
            "detail": (
                "Name, email, and phone detected cleanly."
                if contact_pts == 10
                else "Ensure full name, email address, and phone number appear at the top of your resume."
            ),
        },
        {
            "factor": "Resume Section Structure",
            "passed": structure_pts == 10,
            "points": structure_pts,
            "max_points": 10,
            "detail": f"Detected {core_sections_count} core structural sections.",
        },
        {
            "factor": "Standard Headings",
            "passed": headings_pts == 10,
            "points": headings_pts,
            "max_points": 10,
            "detail": (
                "Standard headings detected: " + ", ".join(s.replace("_", " ").title() for s in standard_hits)
                if standard_hits
                else "Use standard headings like Education, Skills, Projects, and Experience."
            ),
        },
        {
            "factor": "Keyword Relevance",
            "passed": kw_coverage >= 55.0,
            "points": keyword_pts,
            "max_points": 15,
            "detail": f"Effective JD keyword coverage is {kw_coverage:.1f}% ({matched_pct:.1f}% full, {partial_pct:.1f}% partial).",
        },
        {
            "factor": "Formatting Consistency",
            "passed": formatting_pts >= 8,
            "points": formatting_pts,
            "max_points": 10,
            "detail": (
                f"{page_count} page(s), {len(bullet_lines)} bullet points, {len(long_lines)} overly dense line(s)."
            ),
        },
        {
            "factor": "Parsing Quality",
            "passed": parsing_pts == 15,
            "points": parsing_pts,
            "max_points": 15,
            "detail": (
                f"OCR fallback was used ({word_count} words); prefer native text-based PDF/DOCX for maximum parser fidelity."
                if used_ocr
                else f"Clean native text extraction ({word_count} words across {page_count} page(s))."
            ),
        },
        {
            "factor": "Education Section",
            "passed": edu_pts == 8,
            "points": edu_pts,
            "max_points": 8,
            "detail": f"{len(education)} education line(s) extracted." if edu_pts else "Education section not detected.",
        },
        {
            "factor": "Skills Section",
            "passed": skills_pts == 8,
            "points": skills_pts,
            "max_points": 8,
            "detail": f"{len(tech_skills)} technical skill(s) identified.",
        },
        {
            "factor": "Experience Section",
            "passed": exp_pts == 7,
            "points": exp_pts,
            "max_points": 7,
            "detail": f"{len(exp_entries)} work/internship entry(s) extracted." if exp_entries else "No work or internship section found.",
        },
        {
            "factor": "Project Section",
            "passed": proj_pts == 7,
            "points": proj_pts,
            "max_points": 7,
            "detail": f"{len(projects)} project entry(s) extracted." if projects else "No Projects section found.",
        },
    ]

    total_score = round(sum(c["points"] for c in checks), 1)
    if total_score >= 85:
        grade = "High Compatibility"
    elif total_score >= 70:
        grade = "Good Compatibility"
    elif total_score >= 50:
        grade = "Fair Compatibility"
    else:
        grade = "Low Compatibility"

    issues_detected = [f"{c['factor']}: {c['detail']}" for c in checks if not c["passed"]]
    suggested_improvements = []
    for c in checks:
        if not c["passed"]:
            suggested_improvements.append(f"Improve {c['factor']} — {c['detail']}")

    return {
        "ats_score": total_score,
        "max_score": 100,
        "grade": grade,
        "checks": checks,
        "issues_detected": issues_detected,
        "suggested_improvements": suggested_improvements,
        "disclaimer": (
            "Transparency Notice: This ATS Compatibility Score is calculated from ResumeIQ's "
            "open 10-factor parsing and structure checklist—it does not claim to reproduce "
            "any specific company's proprietary ATS algorithm."
        ),
    }
