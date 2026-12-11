"""Personalized 3-tier Learning Roadmap generator derived from actual skill gaps."""

from __future__ import annotations

from typing import Any


def generate_learning_roadmap(
    resume_data: dict[str, Any],
    match_result: dict[str, Any],
    target_role: str,
) -> dict[str, Any]:
    """Generate a structured Priority 1/2/3 roadmap tailored to the resume & JD."""
    missing_skills = match_result.get("missing_skills", [])
    partial_skills = match_result.get("partial_skills", [])
    matched_skills = [m["skill"] for m in match_result.get("matched_skills", [])]
    anchor_stack = ", ".join(matched_skills[:2]) if matched_skills else "your core stack"
    projects = resume_data.get("projects", [])
    proj_ref = projects[0]["title"] if projects else f"a new {target_role} repository"

    priority_1: list[dict[str, str]] = []
    priority_2: list[dict[str, str]] = []
    priority_3: list[dict[str, str]] = []

    for item in missing_skills:
        skill = item["skill"]
        importance = item.get("importance", "Medium")
        why_req = item.get("why_required") or f"Specified as a requirement for {target_role}."
        related = item.get("related_resume_skills", [])
        rel_note = (
            f" Build on your existing experience with {', '.join(related[:2])}."
            if related
            else ""
        )

        entry = {
            "skill": skill,
            "what_to_learn": (
                f"Core concepts, official documentation workflow, and production best practices for {skill}.{rel_note}"
            ),
            "why_it_matters": f"{why_req} Essential for day-to-day {target_role} deliverables.",
            "practical_exercise": (
                f"Complete a hands-on lab applying {skill} alongside {anchor_stack}, including error handling and unit checks."
            ),
            "mini_project": (
                f"Extend '{proj_ref}' or build a focused module integrating {skill} with {anchor_stack} and push documented code to GitHub."
            ),
            "expected_outcome": (
                f"Ability to explain {skill} design trade-offs in interviews and demonstrate working implementation on your resume."
            ),
        }

        if importance == "High":
            entry["priority_tier"] = "Priority 1: Essential Skills"
            priority_1.append(entry)
        elif importance == "Medium":
            entry["priority_tier"] = "Priority 2: Important Supporting Skills"
            priority_2.append(entry)
        else:
            entry["priority_tier"] = "Priority 3: Additional Competitive Skills"
            priority_3.append(entry)

    # Include Partially Matched skills in Priority 2 (need concrete proof rather than net-new learning)
    for item in partial_skills[:4]:
        skill = item["skill"]
        priority_2.append(
            {
                "skill": skill,
                "priority_tier": "Priority 2: Important Supporting Skills",
                "what_to_learn": f"Deepen practical usage of {skill} beyond introductory/listed familiarity.",
                "why_it_matters": f"Currently {item['context']} Demonstrating applied usage raises your {target_role} match score.",
                "practical_exercise": f"Implement a testable feature or script using {skill} and benchmark its behavior.",
                "mini_project": f"Add a concrete {skill} feature into '{proj_ref}' and document measurable results.",
                "expected_outcome": f"Moves {skill} from a listed/partial skill to verified project evidence.",
            }
        )

    roadmap_items = priority_1 + priority_2 + priority_3
    counts = {
        "Priority 1: Essential": len(priority_1),
        "Priority 2: Supporting": len(priority_2),
        "Priority 3: Competitive": len(priority_3),
    }

    return {
        "priority_1": priority_1,
        "priority_2": priority_2,
        "priority_3": priority_3,
        "roadmap_items": roadmap_items,
        "counts": counts,
    }
