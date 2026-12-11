"""Dynamic AI/NLP Interview Preparation question generator."""

from __future__ import annotations

from typing import Any


def generate_interview_questions(
    resume_data: dict[str, Any],
    match_result: dict[str, Any],
    exp_proj_result: dict[str, Any],
    target_role: str,
) -> dict[str, Any]:
    """Generate role- and resume-grounded Technical, Project, Experience, and HR questions."""
    matched = match_result.get("matched_skills", [])
    missing = match_result.get("missing_skills", [])
    projects = exp_proj_result.get("project_items", [])
    experiences = exp_proj_result.get("experience_items", [])
    education = resume_data.get("education", [])

    technical_questions: list[dict[str, str]] = []
    project_questions: list[dict[str, str]] = []
    experience_questions: list[dict[str, str]] = []
    hr_questions: list[dict[str, str]] = []

    # 1. Technical Questions (from both matched required skills & high-priority missing skills)
    for m in matched[:3]:
        sk = m["skill"]
        technical_questions.append(
            {
                "category": "Technical",
                "topic": f"{sk} (Matched JD Requirement)",
                "question": f"How have you applied {sk} in practice, and what design trade-offs or debugging challenges did you solve with it?",
                "interviewer_expects": f"Concrete architectural reasoning, edge-case handling, and genuine hands-on familiarity with {sk}.",
                "sample_answer_framework": (
                    f"1) State the exact context from your resume where you used {sk}. "
                    "2) Explain why you chose that approach over alternatives. "
                    "3) Describe one bug or bottleneck you resolved and how you verified the fix."
                ),
            }
        )

    for m in missing[:3]:
        sk = m["skill"]
        technical_questions.append(
            {
                "category": "Technical",
                "topic": f"{sk} (Missing JD Requirement – Gap Prep)",
                "question": f"This {target_role} role requires {sk}. How does {sk} fit into a modern production workflow, and how would you integrate it with your current stack?",
                "interviewer_expects": f"Conceptual clarity on {sk}, honesty about current exposure, and ability to connect it to skills you already know.",
                "sample_answer_framework": (
                    f"1) Define the core problem {sk} solves. "
                    "2) Map it to a related technology you already know from your resume. "
                    "3) Outline how you would prototype or adopt it in your first few weeks."
                ),
            }
        )

    # 2. Project-Based Questions (strictly grounded in actual extracted projects)
    if projects:
        for proj in projects[:4]:
            tech_str = ", ".join(proj["technologies"][:4]) if proj["technologies"] else "the chosen tools"
            project_questions.append(
                {
                    "category": "Project-Based",
                    "topic": f"Project: {proj['title']}",
                    "question": (
                        f"In '{proj['title']}', you used {tech_str}. Walk me through the architecture, "
                        "your specific contribution, and how you tested or validated the outcome."
                    ),
                    "interviewer_expects": "Clear ownership, end-to-end system understanding, and honest reflection on bottlenecks or improvements.",
                    "sample_answer_framework": (
                        f"1) Problem: {proj['problem_solved']}. "
                        f"2) Your Contribution: Describe only the components you built with {tech_str}. "
                        "3) Validation & Next Steps: Explain how you tested it and what you would improve next."
                    ),
                }
            )
    else:
        project_questions.append(
            {
                "category": "Project-Based",
                "topic": "Portfolio Readiness (No Projects Extracted)",
                "question": f"Your uploaded resume did not list a Projects section. Which hands-on coding or coursework artifact best demonstrates your readiness for {target_role}?",
                "interviewer_expects": "A structured walkthrough of any real code, coursework, or lab work you built without overstating scope.",
                "sample_answer_framework": (
                    "1) Introduce a real assignment or personal build you completed. "
                    "2) Explain the tools used and your individual implementation steps. "
                    "3) Mention what you learned and plan to publish on GitHub."
                ),
            }
        )

    # 3. Experience-Based Questions (strictly from actual work experience / internships)
    if experiences:
        for exp in experiences[:3]:
            tech_str = ", ".join(exp["technologies"][:4]) if exp["technologies"] else "your role's workflows"
            experience_questions.append(
                {
                    "category": "Experience-Based",
                    "topic": f"{exp['type']}: {exp['title']}",
                    "question": (
                        f"During '{exp['title']}', how did you collaborate with your team using {tech_str}, "
                        "and how did you handle changing requirements or production issues?"
                    ),
                    "interviewer_expects": "Practical delivery habits (code reviews, debugging, communication) backed by real situations from that role.",
                    "sample_answer_framework": (
                        "STAR Format (using only true events from this role): "
                        "Situation (team/project context) -> Task (your actual responsibility) -> "
                        "Action (technical steps you took) -> Result (verified outcome)."
                    ),
                }
            )
    else:
        experience_questions.append(
            {
                "category": "Experience-Based",
                "topic": "Practical Delivery Readiness (No Formal Work/Internship Listed)",
                "question": f"As an early-career candidate for {target_role}, how do you approach version control, testing, and debugging when working on a multi-step engineering task?",
                "interviewer_expects": "Structured engineering habits, willingness to learn team workflows, and examples from academic or personal projects.",
                "sample_answer_framework": (
                    "1) Describe how you break down tasks and track changes in Git. "
                    "2) Explain how you test edge cases and reproduce bugs. "
                    "3) Reference a real example from your coursework or projects."
                ),
            }
        )

    # 4. HR / Role-Fit Questions
    edu_note = education[0] if education else "your academic background"
    gap_note = missing[0]["skill"] if missing else "new domain tools"
    hr_questions.extend(
        [
            {
                "category": "HR & Role Fit",
                "topic": f"Motivation for {target_role}",
                "question": f"Why are you targeting the {target_role} role, and how does your background ({edu_note}) prepare you for it?",
                "interviewer_expects": "Genuine alignment between your real preparation, learning trajectory, and the responsibilities of the role.",
                "sample_answer_framework": (
                    "1) Connect your verified coursework/projects to the core problems of this role. "
                    "2) Highlight 1–2 matched strengths from your resume. "
                    "3) Explain what excites you about growing in this team."
                ),
            },
            {
                "category": "HR & Role Fit",
                "topic": "Addressing Skill Gaps & Continuous Learning",
                "question": f"When joining a {target_role} team that uses tools you have limited experience with (such as {gap_note}), how do you ramp up quickly?",
                "interviewer_expects": "Self-awareness, structured learning habits, and honesty about what you know vs. what you are actively learning.",
                "sample_answer_framework": (
                    "1) Share a real instance where you learned an unfamiliar tool quickly. "
                    "2) Describe your step-by-step ramp-up process (docs -> small prototype -> tests -> feedback)."
                ),
            },
            {
                "category": "HR & Role Fit",
                "topic": "Team Collaboration & Feedback",
                "question": "Tell me about a time you received critical feedback on your code or approach and how you responded.",
                "interviewer_expects": "Coachability, ego-free engineering mindset, and clear communication.",
                "sample_answer_framework": (
                    "1) Briefly state the feedback you received in a real project/team setting. "
                    "2) Explain how you verified and applied the improvement. "
                    "3) Note what habit you changed going forward."
                ),
            },
        ]
    )

    all_questions = technical_questions + project_questions + experience_questions + hr_questions
    return {
        "technical_questions": technical_questions,
        "project_questions": project_questions,
        "experience_questions": experience_questions,
        "hr_questions": hr_questions,
        "all_questions": all_questions,
    }
