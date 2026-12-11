"""Comprehensive end-to-end tests for the Intelligent Resume Intelligence Platform."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from modules.ats_evaluator import evaluate_ats_compatibility
from modules.experience_analyzer import analyze_experience_and_projects
from modules.interview_prep import generate_interview_questions
from modules.jd_processor import load_role_job_descriptions, parse_job_description
from modules.llm_enhancer import get_llm_status
from modules.matching_engine import run_matching_engine
from modules.recommendation_engine import (
    build_job_readiness_report,
    generate_recommendations_and_rewrites,
)
from modules.report_generator import generate_pdf_report
from modules.resume_parser import parse_resume
from modules.roadmap_generator import generate_learning_roadmap
from utils.validators import validate_job_description, validate_uploaded_resume


def _build_pdf(path: Path, lines: list[str]) -> Path:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    _, height = LETTER
    y = height - 48
    for line in lines:
        if y < 48:
            c.showPage()
            y = height - 48
        c.setFont("Helvetica", 10)
        c.drawString(48, y, line)
        y -= 15
    c.save()
    return path


def _build_docx(
    path: Path, paragraphs: list[str], table_rows: list[tuple[str, str]] | None = None
) -> Path:
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=2)
        for idx, (col1, col2) in enumerate(table_rows):
            table.rows[idx].cells[0].text = col1
            table.rows[idx].cells[1].text = col2
    doc.save(str(path))
    return path


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_pdf_and_docx_extraction_with_explicit_experience(tmp_path: Path):
    pdf_path = _build_pdf(
        tmp_path / "backend_candidate.pdf",
        [
            "Jordan Lee",
            "jordan.lee@example.org | +1 415 555 0199 | github.com/jordanlee | linkedin.com/in/jordanlee",
            "EDUCATION",
            "B.S. in Computer Science, State University (2020 - 2024)",
            "WORK EXPERIENCE",
            "Software Engineer at Acme Cloud | Jan 2023 - Dec 2024",
            "- Built scalable REST APIs with Python, FastAPI, PostgreSQL, and Redis.",
            "- Deployed Docker containers on AWS using GitHub Actions CI/CD.",
            "INTERNSHIPS",
            "Backend Intern at DataFlow | May 2022 - Jul 2022",
            "- Worked on unit tests with PyTest and Git workflows.",
            "TECHNICAL SKILLS",
            "Programming: Python, JavaScript, SQL",
            "Frameworks: FastAPI, React.js",
            "Databases: PostgreSQL, Redis",
            "Cloud & DevOps: AWS, Docker, GitHub Actions, Git",
            "PROJECTS",
            "Distributed Cache Proxy",
            "- Engineered a caching service in Python and Redis to reduce latency by 40%.",
            "CERTIFICATIONS",
            "- AWS Certified Developer",
            "ACHIEVEMENTS",
            "- 1st Place, University Systems Hackathon",
        ],
    )
    res_pdf = parse_resume(pdf_path, filename="backend_candidate.pdf")
    assert res_pdf["is_readable"] is True
    assert res_pdf["contact"]["name"] == "Jordan Lee"
    assert res_pdf["total_experience"] is not None
    assert "year" in res_pdf["total_experience"]
    assert "Python" in res_pdf["skills"]["programming_languages"]
    assert "FastAPI" in res_pdf["skills"]["frameworks_libraries"]
    assert "PostgreSQL" in res_pdf["skills"]["databases"]
    assert "AWS" in res_pdf["skills"]["cloud_devops"]
    assert len(res_pdf["work_experience"]) == 1
    assert len(res_pdf["internships"]) == 1
    assert len(res_pdf["projects"]) == 1

    # DOCX without explicit experience dates must report total_experience as None
    docx_path = _build_docx(
        tmp_path / "frontend_candidate.docx",
        [
            "Maya Kapoor",
            "maya.k@example.net",
            "TECHNICAL SKILLS",
            "JavaScript, TypeScript, React.js, HTML, CSS, Git",
            "PROJECTS",
            "Portfolio Dashboard",
            "- Designed responsive React.js UI components with TypeScript.",
        ],
        table_rows=[("CERTIFICATIONS", "Meta Front-End Developer Certificate")],
    )
    res_docx = parse_resume(docx_path.read_bytes(), filename="frontend_candidate.docx")
    assert res_docx["is_readable"] is True
    assert res_docx["total_experience"] is None
    assert res_docx["contact"]["phone"] is None
    assert res_docx["education"] == []
    assert "React.js" in res_docx["skills"]["frameworks_libraries"]


def test_full_intelligence_pipeline_and_11_section_pdf(tmp_path: Path):
    role_jds = load_role_job_descriptions()
    pdf_path = _build_pdf(
        tmp_path / "swe_candidate.pdf",
        [
            "Rohan Verma",
            "rohan@example.com | +91 9876543210 | github.com/rohan",
            "EDUCATION",
            "B.Tech in Computer Science, RV College",
            "INTERNSHIPS",
            "Python Intern at FinTech Labs | Jun 2024 - Aug 2024",
            "- Worked on Python scripts for log validation.",
            "TECHNICAL SKILLS",
            "Python, FastAPI, PostgreSQL, Kubernetes, Git",
            "PROJECTS",
            "API Gateway Service",
            "- Developed RESTful APIs using Python, FastAPI, and PostgreSQL with PyTest.",
        ],
    )
    resume = parse_resume(pdf_path, filename="swe_candidate.pdf")
    jd_text = role_jds["Software Engineer"]
    jd_parsed = parse_job_description(jd_text)

    match = run_matching_engine(resume, jd_parsed)
    # Verify exact mathematical consistency of weighted categories
    assert sum(c["weight"] for c in match["category_breakdown"]) == 100
    assert match["overall_score"] == round(sum(c["score"] for c in match["category_breakdown"]), 1)
    assert match["suitability_label"] in {
        "Excellent Match", "Strong Match", "Moderate Match", "Low Match"
    }
    assert "Kubernetes" in {p["skill"] for p in match["partial_skills"]}
    assert any(m["importance"] in {"High", "Medium", "Low"} and m["why_required"] for m in match["missing_skills"])
    assert "Python" in match["skill_provenance"]["used_in_projects"]

    exp_proj = analyze_experience_and_projects(resume, jd_parsed, match, "Software Engineer")
    assert exp_proj["strongest_experience"] is not None
    assert len(exp_proj["project_items"]) == 1
    assert exp_proj["project_items"][0]["problem_solved"]
    assert len(exp_proj["recommended_projects"]) >= 1
    assert exp_proj["recommended_projects"][0]["status"] == "Suggested Project (Not Completed)"

    ats = evaluate_ats_compatibility(resume, match)
    assert len(ats["checks"]) == 10
    assert "proprietary" in ats["disclaimer"].lower()

    recs = generate_recommendations_and_rewrites(resume, match, ats, exp_proj, "Software Engineer")
    assert len(recs["recommendations"]) >= 1
    assert len(recs["content_rewrites"]) >= 1  # detects "Worked on Python scripts..."

    roadmap = generate_learning_roadmap(resume, match, "Software Engineer")
    assert len(roadmap["roadmap_items"]) >= 1
    assert len(roadmap["priority_1"]) >= 1

    interview = generate_interview_questions(resume, match, exp_proj, "Software Engineer")
    assert len(interview["technical_questions"]) >= 1
    assert len(interview["project_questions"]) >= 1
    assert len(interview["experience_questions"]) >= 1
    assert len(interview["hr_questions"]) >= 1
    # Verify actual project title appears in project questions
    assert "API Gateway Service" in interview["project_questions"][0]["question"]

    readiness = build_job_readiness_report(
        resume, match, exp_proj, recs, roadmap, interview, "Software Engineer"
    )
    assert readiness["overall_match_pct"] == match["overall_score"]
    assert len(readiness["top_five_recommendations"]) >= 1

    pdf_bytes = generate_pdf_report(
        resume,
        "Software Engineer",
        jd_text,
        match,
        exp_proj,
        ats,
        recs,
        roadmap,
        interview,
        readiness,
    )
    assert pdf_bytes.startswith(b"%PDF")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pdf_text = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    assert "1. Candidate Overview" in pdf_text
    assert "4. Skill Gap Analysis" in pdf_text
    assert "7. ATS Compatibility Evaluation" in pdf_text
    assert "10. AI/NLP Interview Preparation Questions" in pdf_text
    assert "11. Final Job Readiness Assessment" in pdf_text


def test_scanned_pdf_and_input_error_handling(tmp_path: Path):
    img = Image.new("RGB", (1100, 480), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default(size=24)
    draw.multiline_text(
        (40, 40),
        "Aarav Mehta\naarav@example.com\nTECHNICAL SKILLS\nPython, Linux, Docker, Git\nPROJECTS\nBuilt a Python and Docker deployment tool.",
        fill="black",
        font=font,
        spacing=10,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=1100, height=480)
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(scanned_pdf))
    doc.close()

    res = parse_resume(scanned_pdf, filename="scanned.pdf")
    if res["is_readable"]:
        assert res["used_ocr"] is True

    assert not validate_uploaded_resume(None).valid
    assert not validate_uploaded_resume(_FakeUpload("resume.txt", b"hello")).valid
    assert not validate_uploaded_resume(_FakeUpload("bad.pdf", b"bad" * 30)).valid
    assert not validate_uploaded_resume(_FakeUpload("bad.docx", b"bad" * 30)).valid
    assert not validate_job_description("").valid
    assert get_llm_status()["mode"] in {"Local NLP Engine", "Env LLM + Local NLP"}


def test_streamlit_8_tab_platform_rendering(tmp_path: Path):
    at = AppTest.from_file("app.py")
    at.run(timeout=20)
    assert not at.exception
    assert len(at.tabs) == 0

    at.button[0].click().run(timeout=20)
    assert not at.exception
    assert len(at.error) >= 1

    role_jds = load_role_job_descriptions()
    pdf_path = _build_pdf(
        tmp_path / "ui_test.pdf",
        [
            "Priya Nair",
            "priya@example.com | +91 9123456789 | github.com/priya",
            "EDUCATION",
            "B.Tech Computer Science",
            "SKILLS",
            "Python, FastAPI, PostgreSQL, Docker, Git",
            "PROJECTS",
            "Cloud API",
            "- Worked on a FastAPI and PostgreSQL service in Python containerized with Docker.",
        ],
    )
    resume = parse_resume(pdf_path, filename="ui_test.pdf")
    jd_text = role_jds["Python Developer"]
    jd_parsed = parse_job_description(jd_text)
    match = run_matching_engine(resume, jd_parsed)
    exp_proj = analyze_experience_and_projects(resume, jd_parsed, match, "Python Developer")
    ats = evaluate_ats_compatibility(resume, match)
    recs = generate_recommendations_and_rewrites(resume, match, ats, exp_proj, "Python Developer")
    roadmap = generate_learning_roadmap(resume, match, "Python Developer")
    interview = generate_interview_questions(resume, match, exp_proj, "Python Developer")
    readiness = build_job_readiness_report(
        resume, match, exp_proj, recs, roadmap, interview, "Python Developer"
    )
    pdf_bytes = generate_pdf_report(
        resume, "Python Developer", jd_text, match, exp_proj, ats, recs, roadmap, interview, readiness
    )

    at2 = AppTest.from_file("app.py")
    at2.session_state["platform_output"] = {
        "filename": "ui_test.pdf",
        "target_role": "Python Developer",
        "jd_text": jd_text,
        "resume_data": resume,
        "jd_parsed": jd_parsed,
        "match_result": match,
        "exp_proj_result": exp_proj,
        "ats_result": ats,
        "rec_result": recs,
        "roadmap_result": roadmap,
        "interview_result": interview,
        "readiness_report": readiness,
        "pdf_bytes": pdf_bytes,
    }
    at2.run(timeout=20)
    assert not at2.exception
    # 8 main tabs + 4 interview sub-tabs = 12 tab objects total
    assert len(at2.tabs) == 12
    assert len(at2.metric) >= 10
