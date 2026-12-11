"""Professional 11-section downloadable PDF report generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe(val: str | None) -> str:
    if not val:
        return "Not found"
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_pdf_report(
    resume_data: dict[str, Any],
    target_role: str,
    jd_text: str,
    match_result: dict[str, Any],
    exp_proj_result: dict[str, Any],
    ats_result: dict[str, Any],
    rec_result: dict[str, Any],
    roadmap_result: dict[str, Any],
    interview_result: dict[str, Any],
    readiness_report: dict[str, Any],
) -> bytes:
    """Build a complete, readable 11-section PDF intelligence report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleBlue",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0c4a6e"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=11,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    small_style = ParagraphStyle(
        "SmallClean",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#475569"),
    )

    contact = resume_data.get("contact", {})
    skills = resume_data.get("skills", {})
    story: list[Any] = [
        Paragraph("Resume Intelligence &amp; Job Readiness Report", title_style),
        Paragraph(
            f"<b>Target Role:</b> {_safe(target_role)} &nbsp;|&nbsp; "
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            small_style,
        ),
        Spacer(1, 8),
    ]

    # 1. Candidate Overview
    story.append(Paragraph("1. Candidate Overview", h2_style))
    edu_summary = "; ".join(resume_data.get("education", [])[:2]) or "Not found"
    cert_summary = "; ".join(resume_data.get("certifications", [])[:3]) or "Not found"
    story.append(
        Paragraph(
            f"<b>Name:</b> {_safe(contact.get('name'))} &nbsp;|&nbsp; "
            f"<b>Email:</b> {_safe(contact.get('email'))} &nbsp;|&nbsp; "
            f"<b>Phone:</b> {_safe(contact.get('phone'))}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>LinkedIn:</b> {_safe(contact.get('linkedin'))} &nbsp;|&nbsp; "
            f"<b>GitHub:</b> {_safe(contact.get('github'))}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Education:</b> {_safe(edu_summary)} &nbsp;|&nbsp; "
            f"<b>Explicit Experience:</b> {_safe(resume_data.get('total_experience') or 'Not explicitly stated')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Projects:</b> {len(resume_data.get('projects', []))} &nbsp;|&nbsp; "
            f"<b>Internships:</b> {len(resume_data.get('internships', []))} &nbsp;|&nbsp; "
            f"<b>Technical Skills:</b> {len(skills.get('technical_skills', []))} &nbsp;|&nbsp; "
            f"<b>Certifications:</b> {_safe(cert_summary)}",
            body_style,
        )
    )

    # 2. Selected Job Description
    story.append(Paragraph("2. Selected Job Description (Excerpt)", h2_style))
    jd_excerpt = jd_text.strip()[:1400] + ("..." if len(jd_text.strip()) > 1400 else "")
    for line in jd_excerpt.splitlines()[:18]:
        if line.strip():
            story.append(Paragraph(_safe(line.strip()), small_style))

    # 3. Overall Matching Score
    story.append(Paragraph("3. Overall Matching Score &amp; Suitability", h2_style))
    story.append(
        Paragraph(
            f"<b>Overall Match:</b> {match_result['overall_score']:.1f}% &nbsp;|&nbsp; "
            f"<b>Classification:</b> {_safe(match_result['suitability_label'])} &nbsp;|&nbsp; "
            f"<b>ATS Compatibility:</b> {ats_result['ats_score']:.1f}/100",
            body_style,
        )
    )
    story.append(Paragraph(_safe(match_result["score_explanation"]), small_style))
    story.append(Paragraph(_safe(match_result["suitability_explanation"]), body_style))
    story.append(Spacer(1, 5))

    score_rows = [["Category", "Weight", "Earned", "Category %"]]
    for row in match_result["category_breakdown"]:
        score_rows.append(
            [row["category"], f"{row['weight']}%", f"{row['score']:.1f}/{row['weight']}", f"{row['pct']:.1f}%"]
        )
    t_scores = Table(score_rows, colWidths=[2.8 * inch, 0.9 * inch, 1.3 * inch, 1.2 * inch])
    t_scores.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0284c7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f9ff")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_scores)

    # 4. Skill Gap Analysis
    story.append(Paragraph("4. Skill Gap Analysis", h2_style))
    story.append(
        Paragraph(
            f"<b>Matched ({len(match_result['matched_skills'])}):</b> "
            + _safe(", ".join(m["skill"] for m in match_result["matched_skills"]) or "None"),
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Partially Matched ({len(match_result['partial_skills'])}):</b> "
            + _safe(", ".join(p["skill"] for p in match_result["partial_skills"]) or "None"),
            body_style,
        )
    )
    missing_list = match_result["missing_skills"]
    story.append(
        Paragraph(
            f"<b>Missing ({len(missing_list)}):</b> "
            + _safe(", ".join(f"{m['skill']} [{m['importance']}]" for m in missing_list) or "None"),
            body_style,
        )
    )

    # 5. Experience Analysis
    story.append(Paragraph("5. Experience &amp; Internship Analysis", h2_style))
    exp_items = exp_proj_result.get("experience_items", [])
    if exp_items:
        for exp in exp_items:
            story.append(
                Paragraph(
                    f"• <b>[{_safe(exp['type'])}] {_safe(exp['title'])}</b> "
                    f"(Relevance: {exp['relevance_pct']:.0f}%): {_safe(exp['description'])}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("• No formal work experience or internship entries found.", body_style))

    prov = match_result.get("skill_provenance", {})
    story.append(
        Paragraph(
            f"<b>Skill Provenance:</b> Skills List ({len(prov.get('listed_in_skills_section', []))}) | "
            f"Projects ({len(prov.get('used_in_projects', []))}) | "
            f"Internships ({len(prov.get('demonstrated_in_internships', []))}) | "
            f"Work ({len(prov.get('demonstrated_in_work_experience', []))})",
            small_style,
        )
    )

    # 6. Project Analysis
    story.append(Paragraph("6. Project Relevance Analysis &amp; Recommendations", h2_style))
    proj_items = exp_proj_result.get("project_items", [])
    if proj_items:
        for p in proj_items:
            story.append(
                Paragraph(
                    f"• <b>{_safe(p['title'])}</b> ({p['relevance_pct']:.0f}% — {_safe(p['relevance_label'])}): "
                    f"Tech: {_safe(', '.join(p['technologies']) or 'None')}. {_safe(p['score_explanation'])}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("• No projects found in resume.", body_style))

    for rec_p in exp_proj_result.get("recommended_projects", [])[:2]:
        story.append(
            Paragraph(
                f"• <b>Suggested (Not Completed): {_safe(rec_p['title'])}</b> — "
                f"Closes: {_safe(', '.join(rec_p['missing_skills_demonstrated']))}",
                small_style,
            )
        )

    # 7. ATS Evaluation
    story.append(Paragraph("7. ATS Compatibility Evaluation", h2_style))
    story.append(
        Paragraph(
            f"<b>ATS Checklist Score:</b> {ats_result['ats_score']:.1f}/100 ({_safe(ats_result['grade'])})",
            body_style,
        )
    )
    story.append(Paragraph(_safe(ats_result["disclaimer"]), small_style))
    for issue in ats_result.get("issues_detected", [])[:5]:
        story.append(Paragraph(f"• Issue: {_safe(issue)}", body_style))

    # 8. Resume Improvement Recommendations
    story.append(Paragraph("8. Resume Improvement Recommendations", h2_style))
    for r in rec_result.get("recommendations", [])[:6]:
        story.append(
            Paragraph(
                f"• <b>[{_safe(r['priority'])}] {_safe(r['category'])}:</b> {_safe(r['what_is_wrong'])} "
                f"<i>Fix:</i> {_safe(r['how_to_improve'])}",
                body_style,
            )
        )
    for rw in rec_result.get("content_rewrites", [])[:3]:
        story.append(
            Paragraph(
                f"• <b>Rewrite:</b> \"{_safe(rw['original'])}\" &rarr; \"{_safe(rw['suggested'])}\"",
                small_style,
            )
        )

    # 9. Personalized Learning Roadmap
    story.append(Paragraph("9. Personalized Learning Roadmap", h2_style))
    roadmap_items = roadmap_result.get("roadmap_items", [])
    if roadmap_items:
        for rm in roadmap_items[:7]:
            story.append(
                Paragraph(
                    f"• <b>[{_safe(rm['priority_tier'])}] {_safe(rm['skill'])}:</b> {_safe(rm['what_to_learn'])} "
                    f"<i>Exercise:</i> {_safe(rm['practical_exercise'])}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("• No skill-gap learning items required; focus on interview depth.", body_style))

    # 10. Interview Preparation Questions
    story.append(Paragraph("10. AI/NLP Interview Preparation Questions", h2_style))
    for q in interview_result.get("all_questions", [])[:8]:
        story.append(
            Paragraph(
                f"• <b>[{_safe(q['category'])} | {_safe(q['topic'])}]</b> {_safe(q['question'])}",
                body_style,
            )
        )

    # 11. Final Job Readiness Assessment
    story.append(Paragraph("11. Final Job Readiness Assessment", h2_style))
    story.append(Paragraph(_safe(readiness_report["focus_summary"]), body_style))
    story.append(
        Paragraph(
            f"<b>Strongest Technical Skills:</b> {_safe(', '.join(readiness_report['strongest_technical_skills']) or 'None')} &nbsp;|&nbsp; "
            f"<b>Missing Critical Skills:</b> {_safe(', '.join(readiness_report['missing_critical_skills']) or 'None')}",
            body_style,
        )
    )
    for idx, top_rec in enumerate(readiness_report.get("top_five_recommendations", []), start=1):
        story.append(Paragraph(f"{idx}. {_safe(top_rec)}", small_style))

    doc.build(story)
    return buffer.getvalue()
