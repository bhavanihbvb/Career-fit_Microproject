"""Intelligent resume recommendation, content rewrite, and job readiness engine."""

from __future__ import annotations

import re
from typing import Any

WEAK_VERBS_MAP: dict[str, str] = {
    "worked on": "Developed",
    "helped with": "Collaborated on",
    "assisted with": "Supported",
    "assisted": "Supported",
    "did": "Executed",
    "made": "Created",
    "responsible for": "Led",
    "involved in": "Contributed to",
    "handled": "Managed",
    "tried": "Prototyped",
}

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|x|ms|s|sec|seconds|users|records|requests|clients|hours|days|\+)\b",
    re.IGNORECASE,
)
IRRELEVANT_INFO_RE = re.compile(
    r"\b(?:marital status|date of birth|dob|father'?s name|mother'?s name|hobbies|nationality|passport|religion|declaration)\b",
    re.IGNORECASE,
)


def _rewrite_weak_sentence(sentence: str, weak_phrase: str) -> str:
    """Upgrade weak action phrasing while preserving ONLY facts present in the original line."""
    strong = WEAK_VERBS_MAP.get(weak_phrase.lower(), "Developed")
    updated = re.sub(
        rf"^\s*{re.escape(weak_phrase)}\b",
        strong,
        sentence.strip(),
        flags=re.IGNORECASE,
    )
    if updated == sentence.strip():
        updated = re.sub(
            rf"\b{re.escape(weak_phrase)}\b",
            strong.lower(),
            sentence.strip(),
            flags=re.IGNORECASE,
        )
    return updated


def generate_recommendations_and_rewrites(
    resume_data: dict[str, Any],
    match_result: dict[str, Any],
    ats_result: dict[str, Any],
    exp_proj_result: dict[str, Any],
    target_role: str,
) -> dict[str, Any]:
    """Identify resume issues, explain impact, and provide truthful copyable improvements."""
    text = resume_data.get("text", "")
    sections = resume_data.get("sections", {})
    contact = resume_data.get("contact", {})
    projects = resume_data.get("projects", [])
    exp_items = exp_proj_result.get("experience_items", [])
    proj_items = exp_proj_result.get("project_items", [])

    recommendations: list[dict[str, Any]] = []
    content_rewrites: list[dict[str, str]] = []

    missing_high = [m["skill"] for m in match_result.get("missing_skills", []) if m.get("importance") == "High"]
    missing_all = [m["skill"] for m in match_result.get("missing_skills", [])]
    partial_list = [p["skill"] for p in match_result.get("partial_skills", [])]

    # 1. Missing technical skills / JD keywords
    if missing_high:
        recommendations.append(
            {
                "priority": "High",
                "category": "Missing Technical Skills",
                "what_is_wrong": f"High-importance {target_role} skills are missing: {', '.join(missing_high[:6])}.",
                "why_it_matters": "Recruiters and automated screening tools prioritize core technical requirements when shortlisting.",
                "how_to_improve": "Acquire hands-on familiarity with these tools and add truthful project or coursework bullets demonstrating them.",
                "improved_example": f"Projects / Experience: Applied {missing_high[0]} in [your actual project name] to [your real objective/outcome].",
            }
        )
    elif missing_all:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Missing JD Keywords",
                "what_is_wrong": f"Supporting JD skills not yet demonstrated: {', '.join(missing_all[:6])}.",
                "why_it_matters": "Covering supporting keywords strengthens competitiveness against other applicants.",
                "how_to_improve": "Integrate relevant supporting technologies where you have genuine experience.",
                "improved_example": f"Updated bullet: Implemented [your existing component] using {missing_all[0]} where applicable.",
            }
        )

    # 2. Skills listed without practical context (partially matched)
    if partial_list:
        recommendations.append(
            {
                "priority": "High",
                "category": "Poorly Described Technical Contributions",
                "what_is_wrong": f"Skills appear without concrete implementation context: {', '.join(partial_list[:5])}.",
                "why_it_matters": "Hiring managers trust skills backed by project or work bullets far more than a standalone Skills list.",
                "how_to_improve": "Reference these technologies directly inside your Project or Experience bullets explaining how you used them.",
                "improved_example": f"Instead of listing '{partial_list[0]}' alone, describe how you applied {partial_list[0]} inside one of your existing projects.",
            }
        )

    # 3. Weak project descriptions
    weak_projs = [p for p in proj_items if len(p["description"].split()) < 10]
    for wp in weak_projs[:2]:
        recommendations.append(
            {
                "priority": "High",
                "category": "Weak Project Description",
                "what_is_wrong": f"Project '{wp['title']}' has a sparse description (\"{wp['description']}\").",
                "why_it_matters": "Short or vague project summaries hide your technical depth and problem-solving process.",
                "how_to_improve": "Expand to 2 concise bullets covering: (1) problem solved, (2) technologies used, and (3) observable outcome.",
                "improved_example": f"{wp['title']}: Developed [component] using {', '.join(wp['technologies'][:3]) or '[your actual stack]'} to [problem you solved].",
            }
        )

    # 4. Weak action verbs & copyable rewrites
    candidate_bullets: list[str] = []
    for p in projects:
        candidate_bullets.extend(p.get("bullets") or ([p["description"]] if p.get("description") else []))
    for w in resume_data.get("work_experience", []) + resume_data.get("internships", []):
        candidate_bullets.extend(w.get("bullets") or ([w["description"]] if w.get("description") else []))

    seen_rewrites: set[str] = set()
    for line in candidate_bullets:
        for weak_phrase in WEAK_VERBS_MAP:
            if re.search(rf"\b{re.escape(weak_phrase)}\b", line, re.IGNORECASE):
                rewritten = _rewrite_weak_sentence(line, weak_phrase)
                if line not in seen_rewrites:
                    seen_rewrites.add(line)
                    content_rewrites.append(
                        {
                            "original": line,
                            "suggested": rewritten,
                            "reason": f"Replaced weak phrase '{weak_phrase}' with stronger action verb while preserving your original facts.",
                        }
                    )
                break

    if content_rewrites:
        first_rw = content_rewrites[0]
        recommendations.append(
            {
                "priority": "High",
                "category": "Weak Action Verbs",
                "what_is_wrong": f"Bullet uses weak phrasing: \"{first_rw['original']}\".",
                "why_it_matters": "Strong action verbs immediately communicate ownership and engineering contribution.",
                "how_to_improve": "Lead every bullet with specific verbs like Developed, Engineered, Designed, Automated, or Implemented.",
                "improved_example": first_rw["suggested"],
            }
        )

    # 5. Missing measurable achievements
    metric_hits = METRIC_RE.findall(text)
    if len(metric_hits) < 2:
        sample = candidate_bullets[0] if candidate_bullets else "Project / Experience bullet"
        recommendations.append(
            {
                "priority": "High",
                "category": "Missing Measurable Achievements",
                "what_is_wrong": f"Only {len(metric_hits)} quantifiable metric(s) found across the resume.",
                "why_it_matters": "Concrete numbers (latency, accuracy, users, test coverage) prove real impact.",
                "how_to_improve": "Add verified measurements from your actual projects or work without guessing numbers.",
                "improved_example": sample.rstrip(".") + " — include your actual observed metric (e.g., [X% improvement] or [N records processed]).",
            }
        )

    # 6. Incomplete experience descriptions
    incomplete_exps = [e for e in exp_items if not e["practical_implementation"]]
    for inc in incomplete_exps[:2]:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Incomplete Experience Description",
                "what_is_wrong": f"{inc['type']} '{inc['title']}' lacks clear technical details or bullet breakdown.",
                "why_it_matters": "Recruiters need to see which tools and responsibilities you owned during work or internships.",
                "how_to_improve": "Break responsibilities into 2–3 action-led bullets naming the exact technologies you used.",
                "improved_example": f"{inc['title']}: Implemented [task from your role] using [technologies you actually used].",
            }
        )

    # 7. Missing important resume sections
    missing_sections = [
        sec.replace("_", " ").title()
        for sec in ("summary", "education", "skills", "projects")
        if sec not in sections
    ]
    if missing_sections or not contact.get("github") or not contact.get("linkedin"):
        missing_parts = list(missing_sections)
        if not contact.get("github"):
            missing_parts.append("GitHub URL")
        if not contact.get("linkedin"):
            missing_parts.append("LinkedIn URL")
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Missing Important Sections / Links",
                "what_is_wrong": f"Missing or undetected resume elements: {', '.join(missing_parts)}.",
                "why_it_matters": "Standard sections and portfolio links make verification effortless for hiring teams and parsers.",
                "how_to_improve": "Add clearly labeled headings and active GitHub/LinkedIn links in your header.",
                "improved_example": "Header: Name | Email | Phone | linkedin.com/in/your-handle | github.com/your-handle",
            }
        )

    # 8. Irrelevant or unnecessary information
    irrelevant_hits = IRRELEVANT_INFO_RE.findall(text)
    if irrelevant_hits:
        recommendations.append(
            {
                "priority": "Low",
                "category": "Irrelevant or Unnecessary Information",
                "what_is_wrong": f"Detected non-technical personal fields ({', '.join(dict.fromkeys(irrelevant_hits))}).",
                "why_it_matters": "Personal details like marital status, DOB, or declarations consume valuable space without helping hiring decisions.",
                "how_to_improve": "Remove personal boilerplate and use that space for technical projects or quantifiable achievements.",
                "improved_example": "Replace personal declaration/hobbies with a concise Technical Skills or Projects bullet.",
            }
        )

    # 9. Additional ATS issues
    if ats_result.get("ats_score", 100) < 75 and ats_result.get("issues_detected"):
        recommendations.append(
            {
                "priority": "Medium",
                "category": "ATS Formatting & Structure",
                "what_is_wrong": ats_result["issues_detected"][0],
                "why_it_matters": "Clean formatting and standard section names reduce parsing errors.",
                "how_to_improve": "Keep formatting single-column, use standard headings, and export as a text-selectable PDF.",
                "improved_example": "Use standard headings: Professional Summary, Technical Skills, Experience, Projects, Education.",
            }
        )

    # Sort by priority: High -> Medium -> Low
    prio_rank = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(key=lambda r: prio_rank.get(r["priority"], 3))

    return {
        "recommendations": recommendations,
        "content_rewrites": content_rewrites,
    }


def build_job_readiness_report(
    resume_data: dict[str, Any],
    match_result: dict[str, Any],
    exp_proj_result: dict[str, Any],
    rec_result: dict[str, Any],
    roadmap_result: dict[str, Any],
    interview_result: dict[str, Any],
    target_role: str,
) -> dict[str, Any]:
    """Assemble the final executive Job Readiness Report."""
    strongest_skills = [
        m["skill"] for m in match_result.get("matched_skills", []) if not m.get("is_soft")
    ][:8]
    missing_critical = [
        m["skill"] for m in match_result.get("missing_skills", []) if m.get("importance") == "High"
    ][:8]
    relevant_projects = [
        f"{p['title']} ({p['relevance_pct']:.0f}%)"
        for p in sorted(
            exp_proj_result.get("project_items", []),
            key=lambda x: x["relevance_pct"],
            reverse=True,
        )[:3]
    ]
    experience_gaps = exp_proj_result.get("experience_gaps", [])[:4]
    top_five_recs = [
        f"[{r['priority']}] {r['category']}: {r['how_to_improve']}"
        for r in rec_result.get("recommendations", [])[:5]
    ]
    learning_priorities = [
        f"{item['priority_tier']}: {item['skill']} — {item['why_it_matters']}"
        for item in roadmap_result.get("roadmap_items", [])[:5]
    ]
    interview_priorities = [
        f"{q['category']}: {q['topic']}"
        for q in interview_result.get("all_questions", [])[:5]
    ]

    score = match_result["overall_score"]
    if score >= 75:
        focus_summary = (
            f"You are well-positioned to apply for {target_role} ({score:.1f}% match). "
            "Focus on rehearsing deep technical/project explanations and refining any supporting skills."
        )
    elif score >= 50:
        focus_summary = (
            f"You have a solid foundation for {target_role} ({score:.1f}% match), but should close "
            f"critical gaps ({', '.join(missing_critical[:3]) or 'missing tools'}) and back up listed skills with project evidence before applying broadly."
        )
    else:
        focus_summary = (
            f"Before applying widely to {target_role} ({score:.1f}% match), prioritize Priority 1 learning goals "
            f"({', '.join(missing_critical[:3]) or 'core role skills'}) and build at least one role-aligned portfolio project."
        )

    return {
        "overall_match_pct": score,
        "suitability_label": match_result["suitability_label"],
        "strongest_technical_skills": strongest_skills,
        "missing_critical_skills": missing_critical,
        "most_relevant_projects": relevant_projects,
        "experience_gaps": experience_gaps,
        "top_five_recommendations": top_five_recs,
        "learning_priorities": learning_priorities,
        "interview_priorities": interview_priorities,
        "focus_summary": focus_summary,
    }
