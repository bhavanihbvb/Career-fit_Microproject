"""Context-aware Resume & JD matching engine with 6-category weighted scoring."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.skill_extractor import normalize_skill_key

PASSIVE_CONTEXT_RE = re.compile(
    r"\b(?:familiar with|basic knowledge|learning|beginner|exposed to|coursework in|interested in)\b",
    re.IGNORECASE,
)
ACTIVE_ACTION_RE = re.compile(
    r"\b(?:built|developed|engineered|implemented|designed|deployed|architected|created|integrated|optimized|automated|tested|maintained|managed|using|with)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _load_local_sentence_transformer():
    """Load SentenceTransformer strictly from local cache if present; never block on network."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        return None


def _compute_text_similarity(text_a: str, text_b: str) -> float:
    """Compute semantic similarity using cached SentenceTransformer or TF-IDF fallback."""
    if not text_a.strip() or not text_b.strip():
        return 0.0

    model = _load_local_sentence_transformer()
    if model is not None:
        try:
            embs = model.encode([text_a[:1500], text_b[:1500]], normalize_embeddings=True)
            sim = float(embs[0] @ embs[1])
            return max(0.0, min(1.0, sim))
        except Exception:
            pass

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform([text_a, text_b])
        return max(0.0, min(1.0, float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])))
    except Exception:
        return 0.0


def _skill_variants(skill: str) -> list[str]:
    variants = [skill.strip()]
    low = skill.strip().lower()
    if low.endswith(".js"):
        variants.extend([skill[:-3], skill[:-3] + "js"])
    elif low.endswith("js") and len(low) > 4:
        variants.extend([skill[:-2], skill[:-2] + ".js"])
    if low == "postgresql":
        variants.append("postgres")
    elif low == "postgres":
        variants.append("postgresql")
    if low in {"rest api", "rest apis", "restful api", "restful apis"}:
        variants.extend(["rest api", "rest apis", "restful api", "restful apis"])
    if low in {"ci/cd", "ci cd"}:
        variants.extend(["ci/cd", "continuous integration", "continuous deployment"])
    if low in {"aws", "amazon web services"}:
        variants.extend(["aws", "amazon web services"])
    if low in {"gcp", "google cloud platform", "google cloud"}:
        variants.extend(["gcp", "google cloud", "google cloud platform"])
    return list(dict.fromkeys(v for v in variants if v))


def _find_context_lines(skill: str, lines: list[str]) -> list[str]:
    """Return non-URL lines where skill appears with clean token boundaries."""
    matched_lines: list[str] = []
    variants = _skill_variants(skill)
    for line in lines:
        low = line.lower()
        # Ignore raw URLs / email lines so github.com/python-fan isn't counted as Python experience
        cleaned_line = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", line)
        for var in variants:
            pat = re.compile(
                rf"(?<![A-Za-z0-9_+#]){re.escape(var)}(?![A-Za-z0-9_+#])",
                re.IGNORECASE,
            )
            if pat.search(cleaned_line):
                matched_lines.append(line)
                break
    return matched_lines


def _semantic_skill_lookup(
    jd_skill: str, resume_skills: list[str], evidence_lines: list[str]
) -> tuple[bool, str | None]:
    """Find semantically related skill/concept when exact phrase is absent."""
    norm = normalize_skill_key(jd_skill)
    if len(norm) <= 3 or norm in {"java", "c++", "c#", ".net", "sql", "git", "aws", "gcp"}:
        return False, None

    best_ratio = 0.0
    best_match: str | None = None
    for rs in resume_skills:
        r_norm = normalize_skill_key(rs)
        if len(r_norm) <= 3 or {"java", "javascript"} == {norm, r_norm}:
            continue
        ratio = fuzz.token_set_ratio(norm, r_norm) / 100.0
        if ratio > best_ratio:
            best_ratio = ratio
            best_match = rs

    if best_ratio >= 0.84 and best_match:
        return True, best_match

    # Try SentenceTransformer or char-ngram TF-IDF against evidence bullets
    model = _load_local_sentence_transformer()
    candidates = [s for s in resume_skills if len(s) >= 4] + [
        l for l in evidence_lines if len(l.split()) >= 4
    ]
    if not candidates:
        return False, None

    if model is not None:
        try:
            q_emb = model.encode([jd_skill], normalize_embeddings=True)[0]
            c_embs = model.encode(candidates[:60], normalize_embeddings=True)
            sims = c_embs @ q_emb
            idx = int(sims.argmax())
            if float(sims[idx]) >= 0.62:
                return True, candidates[idx][:60]
        except Exception:
            pass

    try:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        mat = vec.fit_transform([jd_skill] + candidates[:60])
        sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        idx = int(sims.argmax())
        if float(sims[idx]) >= 0.56:
            return True, candidates[idx][:60]
    except Exception:
        pass

    return False, None


def evaluate_education_relevance(
    resume_edu: list[str], jd_qualifications: list[str]
) -> dict[str, Any]:
    """Score educational qualification relevance dynamically (0.0 to 1.0)."""
    if not resume_edu:
        return {
            "score_ratio": 0.0,
            "status": "Education not found in resume",
            "matched_details": [],
        }

    edu_text = " ".join(resume_edu).lower()
    qual_text = " ".join(jd_qualifications).lower()

    has_degree = bool(
        re.search(
            r"\b(?:b\.?tech|b\.?e\.?|b\.?sc|bachelor|m\.?tech|m\.?sc|master|mca|bca|ph\.?d|diploma)\b",
            edu_text,
        )
    )
    has_cs_field = bool(
        re.search(
            r"\b(?:computer science|information technology|software|engineering|data science|artificial intelligence|electronics)\b",
            edu_text,
        )
    )

    if not jd_qualifications:
        ratio = 1.0 if (has_degree and has_cs_field) else (0.75 if has_degree else 0.5)
        return {
            "score_ratio": ratio,
            "status": "Education section detected",
            "matched_details": resume_edu,
        }

    requires_bachelor = "bachelor" in qual_text or "degree" in qual_text
    requires_master = "master" in qual_text and "bachelor" not in qual_text
    requires_cs = any(
        term in qual_text
        for term in ("computer science", "information technology", "software", "data science")
    )

    score = 0.4  # Base credit for having education listed
    if has_degree and not (requires_master and "master" not in edu_text and "m.tech" not in edu_text):
        score += 0.35
    if (not requires_cs) or has_cs_field:
        score += 0.25

    score = min(1.0, score)
    status = (
        "Meets educational qualification requirements"
        if score >= 0.85
        else ("Partially aligns with JD education requirements" if score >= 0.5 else "Does not clearly match required degree/field")
    )
    return {
        "score_ratio": round(score, 2),
        "status": status,
        "matched_details": resume_edu,
    }


def _derive_importance(req: dict[str, Any]) -> str:
    """Assign High, Medium, or Low importance based on JD section tier and skill type."""
    if req.get("is_soft"):
        return "Low"
    if req.get("tier") == "Essential":
        if req.get("bucket") in {"programming_languages", "frameworks_libraries", "databases", "cloud_devops"}:
            return "High"
        return "Medium"
    return "Low"


def _find_related_resume_skills(req: dict[str, Any], resume_skills_dict: dict[str, list[str]]) -> list[str]:
    """Find related skills already present in the candidate's resume."""
    bucket = req.get("bucket", "other_technical")
    same_bucket = list(resume_skills_dict.get(bucket, []))
    if same_bucket:
        return same_bucket[:4]
    # Fallback to fuzzy overlap across all technical skills
    all_tech = resume_skills_dict.get("technical_skills", [])
    norm = normalize_skill_key(req["skill"])
    scored = sorted(
        ((fuzz.token_set_ratio(norm, normalize_skill_key(s)), s) for s in all_tech),
        key=lambda x: x[0],
        reverse=True,
    )
    return [s for sc, s in scored[:3] if sc >= 40]


def _classify_suitability(
    overall_score: float,
    matched_count: int,
    missing_high_count: int,
    exp_score_20: float,
    proj_score_20: float,
) -> tuple[str, str]:
    """Classify candidate suitability with an evidence-backed explanation."""
    if overall_score >= 80.0:
        label = "Excellent Match"
        reason = (
            f"Candidate achieved {overall_score:.1f}% overall alignment with {matched_count} context-backed "
            f"JD skill matches and strong project/experience evidence ({proj_score_20:.1f}/20 projects, {exp_score_20:.1f}/20 experience)."
        )
    elif overall_score >= 65.0:
        label = "Strong Match"
        reason = (
            f"Candidate demonstrates solid readiness ({overall_score:.1f}%) with {matched_count} matched skills, "
            f"though addressing {missing_high_count} high-importance gap(s) would further strengthen the profile."
        )
    elif overall_score >= 45.0:
        label = "Moderate Match"
        reason = (
            f"Candidate shows partial fit ({overall_score:.1f}%): foundational overlap exists, but {missing_high_count} "
            f"high-importance JD skill(s) or deeper project/experience evidence are needed."
        )
    else:
        label = "Low Match"
        reason = (
            f"Current alignment is {overall_score:.1f}% because key JD requirements ({missing_high_count} high-importance gaps) "
            f"and role-specific experience/project evidence are largely missing."
        )
    return label, reason


def run_matching_engine(
    resume_data: dict[str, Any],
    jd_parsed: dict[str, Any],
) -> dict[str, Any]:
    """Perform context-aware matching and compute the 6-category weighted score."""
    requirements = jd_parsed.get("requirements", [])
    resume_skills = resume_data.get("skills", {}).get("all_skills", [])

    # Build context-segmented line lists
    evidence_entries = (
        resume_data.get("projects", [])
        + resume_data.get("work_experience", [])
        + resume_data.get("internships", [])
    )
    evidence_lines: list[str] = []
    for entry in evidence_entries:
        evidence_lines.append(entry.get("title", ""))
        evidence_lines.extend(entry.get("bullets", []))
        if not entry.get("bullets") and entry.get("description"):
            evidence_lines.append(entry["description"])
    evidence_lines = [l for l in evidence_lines if l.strip()]

    skills_section_lines = [
        l.strip()
        for l in resume_data.get("sections", {}).get("skills", "").splitlines()
        if l.strip()
    ]
    other_lines = [
        l.strip()
        for l in (
            (resume_data.get("summary") or "")
            + "\n"
            + "\n".join(resume_data.get("certifications") or [])
        ).splitlines()
        if l.strip()
    ]

    matched_skills: list[dict[str, Any]] = []
    partial_skills: list[dict[str, Any]] = []
    missing_skills: list[dict[str, Any]] = []

    for req in requirements:
        skill = req["skill"]
        ev_hits = _find_context_lines(skill, evidence_lines)
        sk_hits = _find_context_lines(skill, skills_section_lines)
        other_hits = _find_context_lines(skill, other_lines)

        # Evaluate context quality
        active_ev_hits = [
            l for l in ev_hits
            if not PASSIVE_CONTEXT_RE.search(l)
            and (ACTIVE_ACTION_RE.search(l) or len(l.split()) >= 4)
        ]

        if active_ev_hits:
            matched_skills.append(
                {
                    **req,
                    "status": "Matched",
                    "context": f"Demonstrated in project/experience: \"{active_ev_hits[0][:90]}\"",
                    "credit": 1.0,
                }
            )
        elif ev_hits or (sk_hits and other_hits):
            # Present in passive context or listed + mentioned in summary/certs
            sample = (ev_hits or sk_hits or other_hits)[0]
            if ev_hits and PASSIVE_CONTEXT_RE.search(sample):
                partial_skills.append(
                    {
                        **req,
                        "status": "Partially Matched",
                        "context": f"Mentioned passively without hands-on action: \"{sample[:85]}\"",
                        "credit": 0.5,
                    }
                )
            else:
                matched_skills.append(
                    {
                        **req,
                        "status": "Matched",
                        "context": f"Confirmed in technical profile: \"{sample[:85]}\"",
                        "credit": 1.0,
                    }
                )
        elif sk_hits:
            partial_skills.append(
                {
                    **req,
                    "status": "Partially Matched",
                    "context": "Listed in Skills section only; add project or experience evidence.",
                    "credit": 0.5,
                }
            )
        else:
            is_sem, sem_ref = _semantic_skill_lookup(skill, resume_skills, evidence_lines)
            if is_sem and sem_ref:
                partial_skills.append(
                    {
                        **req,
                        "status": "Partially Matched",
                        "context": f"Semantically similar to '{sem_ref}' in your resume.",
                        "credit": 0.5,
                    }
                )
            else:
                importance = _derive_importance(req)
                related = _find_related_resume_skills(req, resume_data.get("skills", {}))
                source_line = req.get("source_line", "").strip()
                why_required = (
                    f"Specified in JD ({req.get('tier', 'Essential')}): \"{source_line[:110]}\""
                    if source_line
                    else f"Listed as a {req.get('tier', 'Essential')} requirement in the job description."
                )
                anchor = ", ".join(related[:2]) if related else "your existing projects"
                how_to_demo = (
                    f"Build a focused feature or mini-project combining {skill} with {anchor}, and document concrete outcomes in your Projects section."
                )
                missing_skills.append(
                    {
                        **req,
                        "status": "Missing",
                        "context": "Not found with relevant context in the resume.",
                        "credit": 0.0,
                        "importance": importance,
                        "why_required": why_required,
                        "related_resume_skills": related,
                        "how_to_demonstrate": how_to_demo,
                    }
                )

    all_evaluated = matched_skills + partial_skills + missing_skills
    total_reqs = len(all_evaluated)
    matched_pct = round((len(matched_skills) / total_reqs) * 100, 1) if total_reqs else 0.0
    partial_pct = round((len(partial_skills) / total_reqs) * 100, 1) if total_reqs else 0.0
    missing_pct = round((len(missing_skills) / total_reqs) * 100, 1) if total_reqs else 0.0

    # --- Weighted 6-Category Scoring (35 / 20 / 20 / 10 / 10 / 5 = 100%) ---
    # 1. Technical Skills Match (35%)
    tech_eval = [
        item for item in all_evaluated
        if not item["is_soft"] and item["bucket"] != "tools_technologies"
    ]
    tech_ratio = (
        sum(item["credit"] for item in tech_eval) / len(tech_eval)
        if tech_eval
        else (sum(item["credit"] for item in all_evaluated) / total_reqs if total_reqs else 0.0)
    )
    tech_score_35 = round(tech_ratio * 35.0, 1)

    # 2. Experience Relevance (20%)
    exp_entries = resume_data.get("work_experience", []) + resume_data.get("internships", [])
    exp_text = "\n".join(e.get("raw_text", "") for e in exp_entries)
    jd_resp_text = "\n".join(jd_parsed.get("responsibilities", [])) or jd_parsed.get("raw_text", "")
    if exp_entries and exp_text.strip():
        exp_sim = _compute_text_similarity(exp_text, jd_resp_text)
        # Scale realistic cosine similarity (0.15-0.65) + presence of multiple entries
        exp_skill_hits = sum(
            1 for r in requirements if _find_context_lines(r["skill"], exp_text.splitlines())
        )
        exp_coverage = min(1.0, exp_skill_hits / max(1, min(6, len(requirements))))
        exp_ratio = min(1.0, (exp_sim * 1.35) * 0.55 + exp_coverage * 0.45)
        # Ensure genuine experience gets at least modest base credit if relevant
        exp_ratio = max(0.25 if exp_coverage > 0 else 0.15, exp_ratio)
    else:
        exp_ratio = 0.0
    exp_score_20 = round(exp_ratio * 20.0, 1)

    # 3. Project Relevance (20%)
    projects = resume_data.get("projects", [])
    proj_text = "\n".join(p.get("raw_text", "") for p in projects)
    if projects and proj_text.strip():
        proj_sim = _compute_text_similarity(proj_text, jd_parsed.get("raw_text", ""))
        proj_skill_hits = sum(
            1 for r in requirements if _find_context_lines(r["skill"], proj_text.splitlines())
        )
        proj_coverage = min(1.0, proj_skill_hits / max(1, min(6, len(requirements))))
        proj_ratio = min(1.0, (proj_sim * 1.35) * 0.5 + proj_coverage * 0.5)
        proj_ratio = max(0.25 if proj_coverage > 0 else 0.15, proj_ratio)
    else:
        proj_ratio = 0.0
    proj_score_20 = round(proj_ratio * 20.0, 1)

    # 4. Educational Qualification (10%)
    edu_eval = evaluate_education_relevance(
        resume_data.get("education", []), jd_parsed.get("qualifications", [])
    )
    edu_score_10 = round(edu_eval["score_ratio"] * 10.0, 1)

    # 5. Tools and Technologies (10%)
    tools_eval = [
        item for item in all_evaluated
        if item["bucket"] in {"tools_technologies", "cloud_devops"}
    ]
    if tools_eval:
        tools_ratio = sum(item["credit"] for item in tools_eval) / len(tools_eval)
    else:
        # If JD lists no explicit tools, use general resume tool richness vs JD
        resume_tools = (
            resume_data.get("skills", {}).get("tools_technologies", [])
            + resume_data.get("skills", {}).get("cloud_devops", [])
        )
        tools_ratio = min(1.0, len(resume_tools) / 4.0)
    tools_score_10 = round(tools_ratio * 10.0, 1)

    # 6. Certifications (5%)
    certs = resume_data.get("certifications", [])
    jd_certs = jd_parsed.get("certifications_mentioned", [])
    if not certs:
        cert_ratio = 0.0
    elif jd_certs:
        cert_sim = _compute_text_similarity(" ".join(certs), " ".join(jd_certs))
        cert_ratio = min(1.0, 0.5 + cert_sim)
    else:
        # Relevant technical certifications earn credit proportional to count (up to 2)
        cert_ratio = min(1.0, len(certs) / 2.0)
    cert_score_5 = round(cert_ratio * 5.0, 1)

    overall_score = round(
        tech_score_35 + exp_score_20 + proj_score_20 + edu_score_10 + tools_score_10 + cert_score_5,
        1,
    )

    # Track skill provenance: Skills section vs Projects vs Internships vs Work Experience
    proj_lines = [p.get("raw_text", "") for p in resume_data.get("projects", [])]
    intern_lines = [i.get("raw_text", "") for i in resume_data.get("internships", [])]
    work_lines = [w.get("raw_text", "") for w in resume_data.get("work_experience", [])]

    listed_in_skills = [
        s for s in resume_data.get("skills", {}).get("technical_skills", [])
        if _find_context_lines(s, skills_section_lines)
    ]
    used_in_projects = [
        s for s in resume_data.get("skills", {}).get("technical_skills", [])
        if _find_context_lines(s, proj_lines)
    ]
    demonstrated_in_internships = [
        s for s in resume_data.get("skills", {}).get("technical_skills", [])
        if _find_context_lines(s, intern_lines)
    ]
    demonstrated_in_work = [
        s for s in resume_data.get("skills", {}).get("technical_skills", [])
        if _find_context_lines(s, work_lines)
    ]

    missing_high_count = sum(1 for m in missing_skills if m.get("importance") == "High")
    suitability_label, suitability_explanation = _classify_suitability(
        overall_score, len(matched_skills), missing_high_count, exp_score_20, proj_score_20
    )

    score_explanation = (
        f"Overall Score ({overall_score:.1f}%) = Technical Skills ({tech_score_35:.1f}/35) + "
        f"Experience ({exp_score_20:.1f}/20) + Projects ({proj_score_20:.1f}/20) + "
        f"Education ({edu_score_10:.1f}/10) + Tools & Tech ({tools_score_10:.1f}/10) + "
        f"Certifications ({cert_score_5:.1f}/5)."
    )

    category_breakdown = [
        {"category": "Technical Skills Match", "weight": 35, "score": tech_score_35, "pct": round(tech_ratio * 100, 1)},
        {"category": "Experience Relevance", "weight": 20, "score": exp_score_20, "pct": round(exp_ratio * 100, 1)},
        {"category": "Project Relevance", "weight": 20, "score": proj_score_20, "pct": round(proj_ratio * 100, 1)},
        {"category": "Educational Qualification", "weight": 10, "score": edu_score_10, "pct": round(edu_eval["score_ratio"] * 100, 1)},
        {"category": "Tools & Technologies", "weight": 10, "score": tools_score_10, "pct": round(tools_ratio * 100, 1)},
        {"category": "Certifications", "weight": 5, "score": cert_score_5, "pct": round(cert_ratio * 100, 1)},
    ]

    return {
        "overall_score": overall_score,
        "score_explanation": score_explanation,
        "suitability_label": suitability_label,
        "suitability_explanation": suitability_explanation,
        "category_breakdown": category_breakdown,
        "matched_skills": matched_skills,
        "partial_skills": partial_skills,
        "missing_skills": missing_skills,
        "matched_pct": matched_pct,
        "partial_pct": partial_pct,
        "missing_pct": missing_pct,
        "education_evaluation": edu_eval,
        "total_jd_requirements": total_reqs,
        "skill_provenance": {
            "listed_in_skills_section": listed_in_skills,
            "used_in_projects": used_in_projects,
            "demonstrated_in_internships": demonstrated_in_internships,
            "demonstrated_in_work_experience": demonstrated_in_work,
        },
    }
