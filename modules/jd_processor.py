"""Dynamic Job Description parser and role template loader."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from modules.skill_extractor import (
    classify_skill_bucket,
    extract_skills_from_line,
    is_soft_skill,
    normalize_skill_key,
)

DEFAULT_JDS_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "job_descriptions.json"


def load_role_job_descriptions(
    jds_path: Path | str = DEFAULT_JDS_PATH,
) -> dict[str, str]:
    """Load default job descriptions keyed by role dropdown title."""
    with open(jds_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_job_description(jd_text: str) -> dict[str, Any]:
    """Dynamically extract responsibilities, skills, tools, qualifications, and certifications from JD."""
    if not jd_text or not jd_text.strip():
        return {
            "raw_text": "",
            "responsibilities": [],
            "qualifications": [],
            "certifications_mentioned": [],
            "requirements": [],
            "technical_requirements": [],
            "tools_requirements": [],
            "soft_requirements": [],
        }

    current_section = "general"
    current_tier = "Essential"
    responsibilities: list[str] = []
    qualifications: list[str] = []
    certifications_mentioned: list[str] = []
    requirements_by_key: dict[str, dict[str, Any]] = {}

    desirable_cues = (
        "good-to-have", "good to have", "nice to have", "nice-to-have",
        "preferred", "bonus", "plus", "optional", "desired",
    )
    qualification_re = re.compile(
        r"\b(?:bachelor|master|ph\.?d|b\.?tech|b\.?e\.?|b\.?sc|bca|m\.?tech|mca|degree|diploma|discipline|computer science|information technology)\b",
        re.IGNORECASE,
    )
    cert_re = re.compile(
        r"\b(?:certified|certification|aws certified|azure certified|cka|ckad|scrum master)\b",
        re.IGNORECASE,
    )

    for raw_line in jd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        clean_line = re.sub(r"^\s*(?:[#•\-\*\u2022]+|\d+[.)])\s*", "", line).strip()
        low = clean_line.lower()

        # Detect JD section headings
        if line.startswith("#") or (len(clean_line) <= 45 and clean_line.endswith(":")) or low in {
            "job overview", "responsibilities", "required technical skills",
            "advanced engineering concepts", "ai-assisted development",
            "qualifications", "good-to-have skills", "requirements",
        }:
            if "responsibilit" in low:
                current_section = "responsibilities"
                current_tier = "Essential"
            elif "qualif" in low:
                current_section = "qualifications"
                current_tier = "Essential"
            elif any(cue in low for cue in desirable_cues):
                current_section = "good_to_have"
                current_tier = "Desirable"
            else:
                current_section = "skills"
                current_tier = "Essential"
            continue

        if current_section == "responsibilities" and clean_line:
            responsibilities.append(clean_line)

        if current_section == "qualifications" or qualification_re.search(clean_line):
            qualifications.append(clean_line)

        if cert_re.search(clean_line):
            certifications_mentioned.append(clean_line)

        line_tier = current_tier
        if any(cue in low for cue in desirable_cues):
            line_tier = "Desirable"

        extracted = extract_skills_from_line(clean_line)
        for skill in extracted:
            key = normalize_skill_key(skill)
            soft = is_soft_skill(skill)
            bucket = "soft_skills" if soft else classify_skill_bucket(skill)
            tier = "Desirable" if (soft and current_section != "skills") else line_tier

            if key not in requirements_by_key:
                requirements_by_key[key] = {
                    "skill": skill,
                    "norm_key": key,
                    "bucket": bucket,
                    "tier": tier,
                    "is_soft": soft,
                    "source_line": clean_line,
                }
            elif tier == "Essential":
                requirements_by_key[key]["tier"] = "Essential"

    all_reqs = list(requirements_by_key.values())
    technical_reqs = [
        r for r in all_reqs
        if not r["is_soft"] and r["bucket"] not in {"tools_technologies"}
    ]
    tools_reqs = [
        r for r in all_reqs
        if r["bucket"] in {"tools_technologies", "cloud_devops"}
    ]
    soft_reqs = [r for r in all_reqs if r["is_soft"]]

    return {
        "raw_text": jd_text.strip(),
        "responsibilities": list(dict.fromkeys(responsibilities)),
        "qualifications": list(dict.fromkeys(qualifications)),
        "certifications_mentioned": list(dict.fromkeys(certifications_mentioned)),
        "requirements": all_reqs,
        "technical_requirements": technical_reqs,
        "tools_requirements": tools_reqs,
        "soft_requirements": soft_reqs,
    }
