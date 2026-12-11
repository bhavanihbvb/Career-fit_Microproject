"""Experience, internship, and project relevance analyzer with gap-based project recommendations."""

from __future__ import annotations

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.skill_extractor import extract_skills_from_line, normalize_skill_key

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|x|ms|s|sec|seconds|users|records|requests|clients|hours|days|\+)\b",
    re.IGNORECASE,
)
PROBLEM_CLAUSE_RE = re.compile(
    r"(?:to\s+[a-z]+[^.;,]*|for\s+[a-z]+[^.;,]*|addressing\s+[^.;,]*|solving\s+[^.;,]*)",
    re.IGNORECASE,
)
CONTRIBUTION_VERB_RE = re.compile(
    r"\b(?:architected|built|created|designed|developed|engineered|implemented|integrated|led|managed|optimized|automated|deployed|tested)\b[^.;]*",
    re.IGNORECASE,
)


def _pair_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform([text_a, text_b])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    except Exception:
        return 0.0


def _extract_problem_solved(desc: str) -> str:
    if not desc.strip():
        return "Not described in resume"
    m = PROBLEM_CLAUSE_RE.search(desc)
    if m:
        return m.group(0).strip().capitalize()
    first_sent = re.split(r"(?<=[.!?])\s+", desc.strip())[0]
    return first_sent[:140]


def _extract_contribution(bullets: list[str], desc: str) -> str:
    source = bullets[0] if bullets else desc
    if not source.strip():
        return "Not explicitly stated"
    m = CONTRIBUTION_VERB_RE.search(source)
    if m:
        return m.group(0).strip()[:140]
    return source.strip()[:140]


def _build_recommended_projects(
    missing_skills: list[dict[str, Any]],
    matched_skills: list[dict[str, Any]],
    target_role: str,
) -> list[dict[str, Any]]:
    """Recommend uncompleted mini-project ideas specifically closing missing JD skills."""
    high_or_med = [m for m in missing_skills if m.get("importance") in {"High", "Medium"}]
    pool = high_or_med if high_or_med else list(missing_skills)
    if not pool:
        return []

    anchor = [m["skill"] for m in matched_skills[:2]]
    recommendations: list[dict[str, Any]] = []

    # Group missing skills into up to 2 cohesive, realistic project ideas
    chunk_size = 3
    for idx in range(0, min(len(pool), 6), chunk_size):
        chunk = pool[idx : idx + chunk_size]
        gap_names = [c["skill"] for c in chunk]
        tech_stack = list(dict.fromkeys(gap_names + anchor))
        recommendations.append(
            {
                "title": f"{target_role} Portfolio Project: {' + '.join(gap_names[:2])} Integration",
                "status": "Suggested Project (Not Completed)",
                "problem_statement": (
                    f"Solve a realistic {target_role} workflow challenge that requires integrating "
                    f"{', '.join(gap_names)} with verifiable automated tests and documentation."
                ),
                "technologies": tech_stack,
                "features_to_implement": [
                    f"Core module implementing {gap_names[0]} with clean, modular architecture",
                    f"Integration of {', '.join(gap_names[1:]) if len(gap_names) > 1 else (anchor[0] if anchor else 'data validation')} with error handling",
                    "Automated test suite and reproducible setup README with measured benchmarks",
                ],
                "missing_skills_demonstrated": gap_names,
            }
        )
    return recommendations


def analyze_experience_and_projects(
    resume_data: dict[str, Any],
    jd_parsed: dict[str, Any],
    match_result: dict[str, Any],
    target_role: str,
) -> dict[str, Any]:
    """Perform deep analysis of work experience, internships, projects, and gap-based project ideas."""
    jd_raw = jd_parsed.get("raw_text", "")
    jd_resps = jd_parsed.get("responsibilities", [])
    jd_reqs = jd_parsed.get("requirements", [])
    jd_skill_keys = {r["norm_key"] for r in jd_reqs}
    jd_query = f"{target_role}\n{jd_raw}".strip()

    # 1. Experience & Internship Analysis
    work_exp = resume_data.get("work_experience", [])
    internships = resume_data.get("internships", [])
    all_exp = [("Work Experience", e) for e in work_exp] + [("Internship", e) for e in internships]

    analyzed_experience: list[dict[str, Any]] = []
    combined_exp_parts: list[str] = []
    for kind, entry in all_exp:
        raw = entry.get("raw_text", "")
        desc = entry.get("description", "")
        bullets = entry.get("bullets", [])
        combined_exp_parts.append(raw)

        sim = _pair_similarity(raw, jd_query)
        techs = extract_skills_from_line(raw)
        overlap = len({normalize_skill_key(t) for t in techs} & jd_skill_keys)
        rel_pct = round(min(100.0, sim * 135.0 + overlap * 12.0), 1)
        has_practical = bool(techs) and (len(bullets) >= 1 or len(desc.split()) >= 10)

        analyzed_experience.append(
            {
                "type": kind,
                "title": entry["title"],
                "responsibilities": bullets if bullets else ([desc] if desc else ["Not detailed in resume"]),
                "description": desc or "No description provided",
                "technologies": techs,
                "technical_contribution": _extract_contribution(bullets, desc),
                "practical_implementation": has_practical,
                "relevance_pct": rel_pct,
                "is_relevant": rel_pct >= 25.0 or overlap >= 1,
            }
        )

    strongest_experience = (
        max(analyzed_experience, key=lambda x: x["relevance_pct"])
        if analyzed_experience
        else None
    )

    combined_exp_text = "\n".join(combined_exp_parts)
    covered_responsibilities: list[str] = []
    experience_gaps: list[str] = []
    exp_extracted_keys = {normalize_skill_key(t) for t in extract_skills_from_line(combined_exp_text)}

    for resp in jd_resps:
        resp_keys = {normalize_skill_key(s) for s in extract_skills_from_line(resp)}
        exp_sim = _pair_similarity(combined_exp_text, resp)
        if exp_sim >= 0.16 or (resp_keys & exp_extracted_keys):
            covered_responsibilities.append(resp)
        else:
            experience_gaps.append(resp)

    if not all_exp:
        experience_gaps.insert(
            0,
            "No work experience or internship section found in the uploaded resume.",
        )

    # 2. Project Relevance Analyzer
    analyzed_projects: list[dict[str, Any]] = []
    missing_high_skills = [
        m["skill"] for m in match_result.get("missing_skills", []) if m.get("importance") == "High"
    ]

    for proj in resume_data.get("projects", []):
        raw = proj.get("raw_text", "")
        desc = proj.get("description", "")
        bullets = proj.get("bullets", [])
        techs = extract_skills_from_line(raw)
        proj_keys = {normalize_skill_key(t) for t in techs}
        overlap_skills = [r["skill"] for r in jd_reqs if r["norm_key"] in proj_keys]
        overlap_count = len(overlap_skills)

        sim = _pair_similarity(raw, jd_query)
        rel_pct = round(min(100.0, sim * 140.0 + overlap_count * 14.0), 1)
        if rel_pct >= 55:
            rel_label = "Highly Relevant"
        elif rel_pct >= 25:
            rel_label = "Moderately Relevant"
        else:
            rel_label = "Low Relevance"

        # Missing concepts relative to the project & JD
        missing_concepts = [s for s in missing_high_skills if normalize_skill_key(s) not in proj_keys][:4]
        score_explanation = (
            f"Matches {overlap_count} JD skill(s) ({', '.join(overlap_skills[:4]) or 'none directly'}) "
            f"with {round(sim * 100, 0):.0f}% textual similarity to {target_role}."
        )

        analyzed_projects.append(
            {
                "title": proj["title"],
                "description": desc or "No project description found.",
                "technologies": techs,
                "problem_solved": _extract_problem_solved(desc),
                "candidate_contribution": _extract_contribution(bullets, desc),
                "relevance_pct": rel_pct,
                "relevance_label": rel_label,
                "missing_concepts": missing_concepts,
                "score_explanation": score_explanation,
                "has_metrics": bool(METRIC_RE.search(desc)),
            }
        )

    recommended_projects = _build_recommended_projects(
        match_result.get("missing_skills", []),
        match_result.get("matched_skills", []),
        target_role,
    )

    return {
        "experience_items": analyzed_experience,
        "strongest_experience": strongest_experience,
        "covered_responsibilities": covered_responsibilities,
        "experience_gaps": experience_gaps,
        "project_items": analyzed_projects,
        "recommended_projects": recommended_projects,
    }
