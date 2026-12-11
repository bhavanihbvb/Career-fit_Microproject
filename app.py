"""Intelligent Resume Analysis & Career Recommendation Platform."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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

BASE_DIR = Path(__file__).resolve().parent
STYLE_PATH = BASE_DIR / "assets" / "style.css"

st.set_page_config(
    page_title="ResumeIQ – Intelligent Resume & Career Platform",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data
def _get_role_jds() -> dict[str, str]:
    return load_role_job_descriptions()


def _circular_progress_chart(score: float) -> go.Figure:
    clamped = max(0.0, min(100.0, score))
    remaining = max(0.0, 100.0 - clamped)
    ring_color = "#0284c7" if clamped >= 65 else ("#d97706" if clamped >= 45 else "#dc2626")

    fig = go.Figure(
        data=[
            go.Pie(
                values=[clamped, remaining],
                hole=0.72,
                sort=False,
                direction="clockwise",
                rotation=90,
                textinfo="none",
                hoverinfo="skip",
                marker=dict(colors=[ring_color, "#dbeafe"], line=dict(width=0)),
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{clamped:.1f}%</b><br><span style='font-size:13px;color:#475569'>Overall Match</span>",
        x=0.5,
        y=0.5,
        font=dict(size=28, color="#0c4a6e"),
        showarrow=False,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=245,
        showlegend=False,
    )
    return fig


def _category_scores_chart(breakdown: list[dict]) -> go.Figure:
    df = pd.DataFrame(breakdown)
    fig = go.Figure(
        go.Bar(
            y=df["category"],
            x=df["score"],
            orientation="h",
            marker_color="#0284c7",
            text=df.apply(lambda r: f"{r['score']:.1f} / {r['weight']}% ({r['pct']:.0f}%)", axis=1),
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Category-Wise Weighted Score Breakdown",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fbff",
        font=dict(color="#0f172a"),
        yaxis=dict(autorange="reversed", title=""),
        xaxis=dict(title="Weighted Points", range=[0, 45], gridcolor="#e2e8f0"),
        height=300,
        margin=dict(l=10, r=20, t=45, b=20),
        autosize=True,
    )
    return fig


def _skills_distribution_chart(match_result: dict) -> go.Figure:
    categories = ["Matched Skills", "Partially Matched", "Missing Skills"]
    counts = [
        len(match_result["matched_skills"]),
        len(match_result["partial_skills"]),
        len(match_result["missing_skills"]),
    ]
    fig = go.Figure(
        go.Bar(
            x=categories,
            y=counts,
            marker_color=["#16a34a", "#eab308", "#dc2626"],
            text=counts,
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Matched vs. Partially Matched vs. Missing Skills",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fbff",
        font=dict(color="#0f172a"),
        height=290,
        margin=dict(l=15, r=15, t=45, b=20),
        yaxis=dict(title="Skill Count", gridcolor="#e2e8f0"),
    )
    return fig


def _skill_provenance_chart(provenance: dict) -> go.Figure:
    stages = ["Skills Section", "Used in Projects", "Internships", "Work Experience"]
    counts = [
        len(provenance.get("listed_in_skills_section", [])),
        len(provenance.get("used_in_projects", [])),
        len(provenance.get("demonstrated_in_internships", [])),
        len(provenance.get("demonstrated_in_work_experience", [])),
    ]
    fig = go.Figure(
        go.Bar(
            x=stages,
            y=counts,
            marker_color=["#60a5fa", "#0284c7", "#0ea5e9", "#0369a1"],
            text=counts,
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Where Skills Are Demonstrated (Provenance)",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fbff",
        font=dict(color="#0f172a"),
        height=290,
        margin=dict(l=15, r=15, t=45, b=20),
        yaxis=dict(title="Technical Skills Count", gridcolor="#e2e8f0"),
    )
    return fig


def _project_relevance_chart(projects: list[dict]) -> go.Figure:
    titles = [p["title"][:34] + ("..." if len(p["title"]) > 34 else "") for p in projects]
    scores = [p["relevance_pct"] for p in projects]
    bar_colors = [
        "#16a34a" if s >= 55 else ("#0284c7" if s >= 25 else "#94a3b8")
        for s in scores
    ]
    fig = go.Figure(
        go.Bar(
            y=titles,
            x=scores,
            orientation="h",
            marker_color=bar_colors,
            text=[f"{s:.0f}%" for s in scores],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Project Relevance to Selected JD",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fbff",
        font=dict(color="#0f172a"),
        yaxis=dict(autorange="reversed", title=""),
        xaxis=dict(title="Relevance %", range=[0, 110], gridcolor="#e2e8f0"),
        height=max(240, len(projects) * 58 + 90),
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def _learning_priority_chart(counts: dict[str, int]) -> go.Figure:
    labels = list(counts.keys())
    values = list(counts.values())
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=["#dc2626", "#f59e0b", "#0284c7"],
            text=values,
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Learning Roadmap Priority Distribution",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fbff",
        font=dict(color="#0f172a"),
        height=270,
        margin=dict(l=15, r=15, t=45, b=20),
        yaxis=dict(title="Skills Count", gridcolor="#e2e8f0"),
    )
    return fig


def _pills_html(items: list[dict], css_class: str, empty_msg: str) -> str:
    if not items:
        return f'<span style="color:#64748b;font-size:0.85rem;">{html.escape(empty_msg)}</span>'
    return "".join(
        f'<span class="ra-pill {css_class}" title="{html.escape(i.get("context", ""))}">{html.escape(i["skill"])}</span>'
        for i in items
    )


def _suitability_css(label: str) -> str:
    return {
        "Excellent Match": "ra-suit-excellent",
        "Strong Match": "ra-suit-strong",
        "Moderate Match": "ra-suit-moderate",
    }.get(label, "ra-suit-low")


def main() -> None:
    _inject_styles()
    role_jds = _get_role_jds()
    role_options = list(role_jds.keys())
    llm_status = get_llm_status()

    with st.sidebar:
        st.header("1. Upload Resume")
        uploaded_file = st.file_uploader(
            "Upload PDF or DOCX resume",
            type=["pdf", "docx"],
            help="Supports PDF (PyMuPDF + OCR fallback) and Word (.docx) resumes.",
        )

        st.header("2. Job Role Selection")
        selected_role = st.selectbox("Select target job role", options=role_options, index=0)

        st.header("3. Job Description")
        jd_mode = st.radio(
            "Job Description source",
            options=["Use Selected Role JD", "Paste Custom JD"],
            horizontal=True,
        )
        default_jd = role_jds[selected_role] if jd_mode == "Use Selected Role JD" else ""
        jd_text = st.text_area(
            "Job Description used for comparison",
            value=default_jd,
            height=175,
            key=f"jd_input_{selected_role}_{jd_mode}",
            placeholder="Paste the complete job description here...",
        )

        analyze_clicked = st.button("Analyze Resume", type="primary", width="stretch")

    st.markdown(
        f"""
        <div class="ra-header">
            <div>
                <div class="ra-title">ResumeIQ – Intelligent Resume &amp; Career Platform</div>
                <div class="ra-subtitle">Dynamic extraction, semantic skill-gap intelligence, ATS evaluation, learning roadmaps &amp; interview preparation</div>
            </div>
            <div>
                <span class="ra-role-badge">Target Role: {html.escape(selected_role)}</span>
                <span class="ra-role-badge" style="background:#0369a1;margin-left:6px;">{html.escape(llm_status['mode'])}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analyze_clicked:
        file_val = validate_uploaded_resume(uploaded_file)
        jd_val = validate_job_description(jd_text)
        errors = [v.error for v in (file_val, jd_val) if not v.valid and v.error]
        if errors:
            for err in errors:
                st.error(err)
            return

        with st.spinner("Running full resume intelligence pipeline..."):
            raw_bytes = uploaded_file.getvalue()
            resume_data = parse_resume(raw_bytes, filename=uploaded_file.name)
            if not resume_data["is_readable"]:
                st.error(resume_data.get("error") or "Could not extract readable text from the uploaded file.")
                return

            jd_parsed = parse_job_description(jd_text)
            if not jd_parsed["requirements"]:
                st.warning(
                    "No clear skill or qualification requirements were detected in the job description. "
                    "Please verify that the job description includes concrete skills or responsibilities."
                )
                return

            match_result = run_matching_engine(resume_data, jd_parsed)
            exp_proj_result = analyze_experience_and_projects(
                resume_data, jd_parsed, match_result, selected_role
            )
            ats_result = evaluate_ats_compatibility(resume_data, match_result)
            rec_result = generate_recommendations_and_rewrites(
                resume_data, match_result, ats_result, exp_proj_result, selected_role
            )
            roadmap_result = generate_learning_roadmap(resume_data, match_result, selected_role)
            interview_result = generate_interview_questions(
                resume_data, match_result, exp_proj_result, selected_role
            )
            readiness_report = build_job_readiness_report(
                resume_data,
                match_result,
                exp_proj_result,
                rec_result,
                roadmap_result,
                interview_result,
                selected_role,
            )
            pdf_bytes = generate_pdf_report(
                resume_data,
                selected_role,
                jd_text,
                match_result,
                exp_proj_result,
                ats_result,
                rec_result,
                roadmap_result,
                interview_result,
                readiness_report,
            )

            st.session_state["platform_output"] = {
                "filename": uploaded_file.name,
                "target_role": selected_role,
                "jd_text": jd_text,
                "resume_data": resume_data,
                "jd_parsed": jd_parsed,
                "match_result": match_result,
                "exp_proj_result": exp_proj_result,
                "ats_result": ats_result,
                "rec_result": rec_result,
                "roadmap_result": roadmap_result,
                "interview_result": interview_result,
                "readiness_report": readiness_report,
                "pdf_bytes": pdf_bytes,
            }

    output = st.session_state.get("platform_output")
    if output is None:
        st.markdown(
            """
            <div class="ra-empty-box">
                <h3>Upload a Resume to Launch Intelligence Analysis</h3>
                <p>Upload a <b>PDF</b> or <b>DOCX</b> resume in the sidebar, select your target role or paste a custom Job Description, and click <b>Analyze Resume</b>.</p>
                <p style="font-size:0.86rem;color:#64748b;">Generates 8 interactive intelligence views and an 11-section downloadable PDF report directly from your uploaded resume and job description.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    resume_data = output["resume_data"]
    match_result = output["match_result"]
    exp_proj_result = output["exp_proj_result"]
    ats_result = output["ats_result"]
    rec_result = output["rec_result"]
    roadmap_result = output["roadmap_result"]
    interview_result = output["interview_result"]
    readiness_report = output["readiness_report"]

    if resume_data.get("used_ocr"):
        st.info("Scanned PDF detected — text was extracted using Tesseract OCR fallback.")

    tabs = st.tabs(
        [
            "1. Overview",
            "2. Skill Gap Analysis",
            "3. Experience & Projects",
            "4. Resume Recommendations",
            "5. ATS Evaluation",
            "6. Learning Roadmap",
            "7. Interview Preparation",
            "8. Download Report",
        ]
    )

    # ------------------------------------------------------------------ TAB 1: OVERVIEW
    with tabs[0]:
        contact = resume_data["contact"]
        skills = resume_data["skills"]
        edu_display = "; ".join(resume_data["education"][:2]) if resume_data["education"] else "Not found"
        cert_display = "; ".join(resume_data["certifications"][:3]) if resume_data["certifications"] else "Not found"
        exp_display = resume_data.get("total_experience") or "Not explicitly stated"

        st.subheader("Candidate Overview")
        st.markdown(
            f"""
            <div class="ra-info-grid">
                <div class="ra-mini-card"><div class="ra-mini-label">Candidate Name</div><div class="ra-mini-value">{html.escape(contact.get('name') or 'Not found')}</div></div>
                <div class="ra-mini-card"><div class="ra-mini-label">Email</div><div class="ra-mini-value">{html.escape(contact.get('email') or 'Not found')}</div></div>
                <div class="ra-mini-card"><div class="ra-mini-label">Phone</div><div class="ra-mini-value">{html.escape(contact.get('phone') or 'Not found')}</div></div>
                <div class="ra-mini-card"><div class="ra-mini-label">Total Experience</div><div class="ra-mini-value">{html.escape(exp_display)}</div></div>
                <div class="ra-mini-card"><div class="ra-mini-label">Education</div><div class="ra-mini-value">{html.escape(edu_display)}</div></div>
                <div class="ra-mini-card"><div class="ra-mini-label">Certifications</div><div class="ra-mini-value">{html.escape(cert_display)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Projects Detected", len(resume_data["projects"]))
        m_col2.metric("Internships Detected", len(resume_data["internships"]))
        m_col3.metric("Technical Skills", len(skills["technical_skills"]))
        m_col4.metric("ATS Compatibility", f"{ats_result['ats_score']:.1f}/100", ats_result["grade"])

        st.divider()
        st.subheader("Overall Resume Match & Candidate Suitability")

        ov_left, ov_right = st.columns([1.0, 1.6], gap="large")
        with ov_left:
            st.plotly_chart(_circular_progress_chart(match_result["overall_score"]), width="stretch")
            suit_cls = _suitability_css(match_result["suitability_label"])
            st.markdown(
                f'<div class="ra-suitability {suit_cls}">{html.escape(match_result["suitability_label"])}</div>',
                unsafe_allow_html=True,
            )
            st.write(match_result["suitability_explanation"])
            with st.expander("How the Overall Score Was Calculated"):
                st.write(match_result["score_explanation"])
                st.caption("Weights sum to 100%: Technical Skills 35%, Experience 20%, Projects 20%, Education 10%, Tools & Tech 10%, Certifications 5%.")

        with ov_right:
            breakdown = {b["category"]: b for b in match_result["category_breakdown"]}
            s1, s2, s3 = st.columns(3)
            s1.metric("Technical Skills", f"{breakdown['Technical Skills Match']['pct']:.0f}%", f"{breakdown['Technical Skills Match']['score']:.1f}/35 pts")
            s2.metric("Experience Relevance", f"{breakdown['Experience Relevance']['pct']:.0f}%", f"{breakdown['Experience Relevance']['score']:.1f}/20 pts")
            s3.metric("Project Relevance", f"{breakdown['Project Relevance']['pct']:.0f}%", f"{breakdown['Project Relevance']['score']:.1f}/20 pts")

            s4, s5, s6 = st.columns(3)
            s4.metric("Education Relevance", f"{breakdown['Educational Qualification']['pct']:.0f}%", f"{breakdown['Educational Qualification']['score']:.1f}/10 pts")
            s5.metric("Tools & Technologies", f"{breakdown['Tools & Technologies']['pct']:.0f}%", f"{breakdown['Tools & Technologies']['score']:.1f}/10 pts")
            s6.metric("Certifications", f"{breakdown['Certifications']['pct']:.0f}%", f"{breakdown['Certifications']['score']:.1f}/5 pts")

            st.plotly_chart(_category_scores_chart(match_result["category_breakdown"]), width="stretch")

        with st.expander("Extracted 16-Field Resume Profile & Raw Text"):
            ex1, ex2 = st.columns(2)
            with ex1:
                st.write(f"**LinkedIn:** {contact.get('linkedin') or 'Not found'}")
                st.write(f"**GitHub:** {contact.get('github') or 'Not found'}")
                st.write("**Programming Languages:** " + (", ".join(skills["programming_languages"]) or "Not found"))
                st.write("**Frameworks & Libraries:** " + (", ".join(skills["frameworks_libraries"]) or "Not found"))
                st.write("**Databases:** " + (", ".join(skills["databases"]) or "Not found"))
                st.write("**Cloud & DevOps:** " + (", ".join(skills["cloud_devops"]) or "Not found"))
            with ex2:
                st.write("**Achievements:** " + ("; ".join(resume_data["achievements"]) or "Not found"))
                st.text_area("Extracted Resume Text", value=resume_data["text"], height=180, disabled=True)

    # ------------------------------------------------------------------ TAB 2: SKILL GAP ANALYSIS
    with tabs[1]:
        st.subheader("Intelligent Skill Gap Analysis")
        sg1, sg2 = st.columns(2, gap="large")
        with sg1:
            st.plotly_chart(_skills_distribution_chart(match_result), width="stretch")
        with sg2:
            st.plotly_chart(_skill_provenance_chart(match_result["skill_provenance"]), width="stretch")

        c_a, c_b, c_c = st.columns(3, gap="medium")
        with c_a:
            st.markdown(
                f"""
                <div class="ra-card">
                    <div class="ra-card-title">A. Matched Skills ({len(match_result['matched_skills'])})</div>
                    <div class="ra-pill-wrap">{_pills_html(match_result['matched_skills'], 'ra-pill-match', 'No matched skills found.')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_b:
            st.markdown(
                f"""
                <div class="ra-card">
                    <div class="ra-card-title">B. Partially Matched ({len(match_result['partial_skills'])})</div>
                    <div class="ra-pill-wrap">{_pills_html(match_result['partial_skills'], 'ra-pill-partial', 'No partially matched skills.')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_c:
            st.markdown(
                f"""
                <div class="ra-card">
                    <div class="ra-card-title">C. Missing Skills ({len(match_result['missing_skills'])})</div>
                    <div class="ra-pill-wrap">{_pills_html(match_result['missing_skills'], 'ra-pill-missing', 'No missing skills!')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Interactive Skill-Gap Table")
        filter_status = st.multiselect(
            "Filter by category",
            options=["Matched", "Partially Matched", "Missing"],
            default=["Matched", "Partially Matched", "Missing"],
        )
        all_skill_rows = (
            match_result["matched_skills"]
            + match_result["partial_skills"]
            + match_result["missing_skills"]
        )
        filtered_rows = [r for r in all_skill_rows if r["status"] in filter_status]
        if filtered_rows:
            df_gap = pd.DataFrame(
                [
                    {
                        "Skill": r["skill"],
                        "Category": r["status"],
                        "Importance": r.get("importance") or ("High" if r.get("tier") == "Essential" else "Medium"),
                        "Evidence / Context": r.get("context", ""),
                        "Why Required / Related": r.get("why_required") or r.get("source_line", ""),
                    }
                    for r in filtered_rows
                ]
            )
            st.dataframe(df_gap, width="stretch", hide_index=True)

        if match_result["missing_skills"]:
            st.markdown("#### Detailed Missing Skills Breakdown")
            for m in match_result["missing_skills"]:
                rel = ", ".join(m.get("related_resume_skills", [])) or "None directly related in resume"
                with st.expander(f"{m['skill']} — Importance: {m['importance']}"):
                    st.write(f"**Why Required:** {m['why_required']}")
                    st.write(f"**Related Skills in Your Resume:** {rel}")
                    st.write(f"**How to Learn or Demonstrate:** {m['how_to_demonstrate']}")

    # ------------------------------------------------------------------ TAB 3: EXPERIENCE & PROJECTS
    with tabs[2]:
        st.subheader("Experience & Internship Analyzer")
        prov = match_result["skill_provenance"]
        p1, p2, p3 = st.columns(3)
        p1.info(
            f"**Listed in Skills Section ({len(prov['listed_in_skills_section'])}):** "
            + (", ".join(prov["listed_in_skills_section"][:10]) or "None")
        )
        p2.success(
            f"**Used in Projects ({len(prov['used_in_projects'])}):** "
            + (", ".join(prov["used_in_projects"][:10]) or "None")
        )
        p3.info(
            f"**Demonstrated in Internships/Work ({len(set(prov['demonstrated_in_internships'] + prov['demonstrated_in_work_experience']))}):** "
            + (", ".join(dict.fromkeys(prov["demonstrated_in_internships"] + prov["demonstrated_in_work_experience"]))[:120] or "None")
        )

        if exp_proj_result["strongest_experience"]:
            se = exp_proj_result["strongest_experience"]
            st.success(
                f"**Strongest Relevant Experience:** [{se['type']}] {se['title']} ({se['relevance_pct']:.0f}% JD relevance)"
            )

        exp_col, gap_col = st.columns([1.3, 1.0], gap="large")
        with exp_col:
            if exp_proj_result["experience_items"]:
                for exp in exp_proj_result["experience_items"]:
                    with st.container(border=True):
                        st.markdown(f"**[{exp['type']}] {exp['title']}** — Relevance: {exp['relevance_pct']:.0f}%")
                        st.progress(min(1.0, exp["relevance_pct"] / 100.0))
                        st.write(f"**Technical Contribution:** {exp['technical_contribution']}")
                        st.write(
                            "**Technologies Used:** "
                            + (", ".join(exp["technologies"]) if exp["technologies"] else "None explicitly named")
                        )
                        st.write(
                            "**Practical Implementation Evidence:** "
                            + ("Yes" if exp["practical_implementation"] else "Limited technical detail")
                        )
            else:
                st.warning("No work experience or internship entries found in this resume.")
        with gap_col:
            st.markdown("#### Experience Gaps vs. JD Responsibilities")
            if exp_proj_result["experience_gaps"]:
                for gap in exp_proj_result["experience_gaps"][:8]:
                    st.write(f"- {gap}")
            else:
                st.success("Your experience covers the extracted JD responsibilities.")

        st.divider()
        st.subheader("Project Relevance Analyzer")
        proj_items = exp_proj_result["project_items"]
        if proj_items:
            st.plotly_chart(_project_relevance_chart(proj_items), width="stretch")
            for proj in proj_items:
                with st.expander(
                    f"{proj['title']} — {proj['relevance_label']} ({proj['relevance_pct']:.0f}%)",
                    expanded=True,
                ):
                    st.write(f"**Problem Solved:** {proj['problem_solved']}")
                    st.write(f"**Candidate Contribution:** {proj['candidate_contribution']}")
                    st.write(
                        "**Technologies Used:** "
                        + (", ".join(proj["technologies"]) if proj["technologies"] else "Not clearly specified")
                    )
                    st.write(
                        "**Missing JD Technologies/Concepts:** "
                        + (", ".join(proj["missing_concepts"]) if proj["missing_concepts"] else "None flagged")
                    )
                    st.caption(f"Score Explanation: {proj['score_explanation']}")
        else:
            st.warning("No projects found in the uploaded resume.")

        st.markdown("#### Recommended Additional Projects (Not Completed Yet)")
        rec_projs = exp_proj_result["recommended_projects"]
        if rec_projs:
            for rp in rec_projs:
                with st.container(border=True):
                    st.markdown(f"**{rp['title']}** *(Status: {rp['status']})*")
                    st.write(f"**Problem Statement:** {rp['problem_statement']}")
                    st.write(f"**Technologies to Use:** {', '.join(rp['technologies'])}")
                    st.write(f"**Missing Skills Demonstrated:** {', '.join(rp['missing_skills_demonstrated'])}")
                    st.write("**Features to Implement:**")
                    for feat in rp["features_to_implement"]:
                        st.write(f"- {feat}")
        else:
            st.success("No missing-skill project additions needed—all extracted JD skills are already covered!")

    # ------------------------------------------------------------------ TAB 4: RECOMMENDATIONS & REWRITES
    with tabs[3]:
        st.subheader("Prioritized Resume Recommendations")
        for rec in rec_result["recommendations"]:
            badge = "🔴" if rec["priority"] == "High" else ("🟠" if rec["priority"] == "Medium" else "🔵")
            with st.container(border=True):
                st.markdown(f"{badge} **[{rec['priority']} Priority] {rec['category']}**")
                st.write(f"**1. What is wrong / missing:** {rec['what_is_wrong']}")
                st.write(f"**2. Why it matters:** {rec['why_it_matters']}")
                st.write(f"**3. How to improve:** {rec['how_to_improve']}")
                st.info(f"**4. Fact-Preserving Example:** {rec['improved_example']}")

        st.divider()
        st.subheader("Resume Content Improvement (Copyable Rewrites)")
        st.caption("Suggestions upgrade phrasing using ONLY facts supported by your uploaded resume.")
        rewrites = rec_result["content_rewrites"]
        if rewrites:
            for idx, rw in enumerate(rewrites, start=1):
                with st.container(border=True):
                    st.markdown(f"**Suggestion #{idx}** — *{rw['reason']}*")
                    st.write(f"**Original:** {rw['original']}")
                    st.write("**Suggested (click copy icon on the right):**")
                    st.code(rw["suggested"], language="text")
        else:
            st.success("No weak action-verb phrasing detected in your project or experience bullets!")

    # ------------------------------------------------------------------ TAB 5: ATS EVALUATION
    with tabs[4]:
        st.subheader("ATS Compatibility Evaluation")
        st.info(ats_result["disclaimer"])
        a1, a2, a3 = st.columns(3)
        a1.metric("ATS Compatibility Score", f"{ats_result['ats_score']:.1f}/100")
        a2.metric("Compatibility Rating", ats_result["grade"])
        a3.metric("Issues Detected", len(ats_result["issues_detected"]))

        ats_df = pd.DataFrame(
            [
                {
                    "ATS Factor": c["factor"],
                    "Status": "Pass" if c["passed"] else "Needs Improvement",
                    "Points": f"{c['points']} / {c['max_points']}",
                    "Details": c["detail"],
                }
                for c in ats_result["checks"]
            ]
        )
        st.dataframe(ats_df, width="stretch", hide_index=True)

        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("#### Issues Detected")
            if ats_result["issues_detected"]:
                for issue in ats_result["issues_detected"]:
                    st.error(issue)
            else:
                st.success("No structural or parsing issues detected.")
        with ac2:
            st.markdown("#### Suggested ATS Improvements")
            if ats_result["suggested_improvements"]:
                for imp in ats_result["suggested_improvements"]:
                    st.info(imp)
            else:
                st.success("Your resume satisfies all 10 ATS checklist criteria.")

    # ------------------------------------------------------------------ TAB 6: LEARNING ROADMAP
    with tabs[5]:
        st.subheader("Personalized Learning Roadmap")
        st.plotly_chart(_learning_priority_chart(roadmap_result["counts"]), width="stretch")

        for tier_title, items in (
            ("Priority 1: Essential Skills", roadmap_result["priority_1"]),
            ("Priority 2: Important Supporting Skills", roadmap_result["priority_2"]),
            ("Priority 3: Additional Competitive Skills", roadmap_result["priority_3"]),
        ):
            st.markdown(f"#### {tier_title} ({len(items)})")
            if not items:
                st.caption("No gaps in this priority tier.")
                continue
            for item in items:
                with st.expander(f"{item['skill']} — {item['priority_tier']}", expanded=(tier_title.startswith("Priority 1"))):
                    st.write(f"**What to learn:** {item['what_to_learn']}")
                    st.write(f"**Why it matters for {output['target_role']}:** {item['why_it_matters']}")
                    st.write(f"**Practical exercise:** {item['practical_exercise']}")
                    st.write(f"**Mini-project suggestion:** {item['mini_project']}")
                    st.write(f"**Expected outcome:** {item['expected_outcome']}")

    # ------------------------------------------------------------------ TAB 7: INTERVIEW PREPARATION
    with tabs[6]:
        st.subheader("AI/NLP Interview Preparation")
        st.caption("Questions are generated dynamically from your uploaded resume and target JD without inventing candidate experience.")
        iq_tabs = st.tabs(
            [
                f"Technical ({len(interview_result['technical_questions'])})",
                f"Project-Based ({len(interview_result['project_questions'])})",
                f"Experience-Based ({len(interview_result['experience_questions'])})",
                f"HR & Role Fit ({len(interview_result['hr_questions'])})",
            ]
        )
        for q_tab, q_list in zip(
            iq_tabs,
            (
                interview_result["technical_questions"],
                interview_result["project_questions"],
                interview_result["experience_questions"],
                interview_result["hr_questions"],
            ),
        ):
            with q_tab:
                for q in q_list:
                    with st.container(border=True):
                        st.markdown(f"**Topic:** `{q['topic']}`")
                        st.markdown(f"**Question:** {q['question']}")
                        st.write(f"**What the interviewer expects:** {q['interviewer_expects']}")
                        with st.expander("Optional Sample Answer Framework"):
                            st.write(q["sample_answer_framework"])

    # ------------------------------------------------------------------ TAB 8: JOB READINESS & DOWNLOAD REPORT
    with tabs[7]:
        st.subheader("Final Job Readiness Report")
        st.info(readiness_report["focus_summary"])

        jr1, jr2 = st.columns(2, gap="large")
        with jr1:
            st.metric("Overall Match Percentage", f"{readiness_report['overall_match_pct']:.1f}%", readiness_report["suitability_label"])
            st.write("**Strongest Technical Skills:** " + (", ".join(readiness_report["strongest_technical_skills"]) or "None matched yet"))
            st.write("**Missing Critical Skills:** " + (", ".join(readiness_report["missing_critical_skills"]) or "None"))
            st.write("**Most Relevant Projects:** " + (", ".join(readiness_report["most_relevant_projects"]) or "None found"))
        with jr2:
            st.markdown("#### Top Five Recommendations")
            for idx, r in enumerate(readiness_report["top_five_recommendations"], start=1):
                st.write(f"{idx}. {r}")
            st.markdown("#### Experience Gaps")
            for g in readiness_report["experience_gaps"]:
                st.write(f"- {g}")

        jr3, jr4 = st.columns(2, gap="large")
        with jr3:
            st.markdown("#### Learning Priorities")
            for lp in readiness_report["learning_priorities"]:
                st.write(f"- {lp}")
        with jr4:
            st.markdown("#### Interview Preparation Priorities")
            for ip in readiness_report["interview_priorities"]:
                st.write(f"- {ip}")

        st.divider()
        st.download_button(
            label="Download Complete 11-Section PDF Report",
            data=output["pdf_bytes"],
            file_name=f"resume_intelligence_report_{output['target_role'].lower().replace(' ', '_')}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )

        p_left, p_right = st.columns(2)
        with p_left:
            with st.expander("Preview Extracted Resume Text"):
                st.text(resume_data["text"])
        with p_right:
            with st.expander("Preview Selected Job Description"):
                st.markdown(output["jd_text"])


if __name__ == "__main__":
    main()
